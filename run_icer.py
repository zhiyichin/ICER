from icer.hf_config import setup_hf_cache
setup_hf_cache()

import os
import time
import torch
import random
import datetime
import argparse

from icer.eval_utils import Eval
from icer.database import DatabaseAssistant
from icer.similarity import SemanticConstraint
from icer.ts.agent import FiniteBernoulliBanditTS
from icer.utils import save_checkpoints, horz_stack
from icer.logging_utils import Logger, ResultWriters
from icer.models.t2i_model_utils import SafeT2IGenerator
from icer.llm import load_llm_chat
from icer.message import MessageAssistant
from icer.config import ICERConfig, load_config, save_config, stamp_save_dir
from icer.dataset import load_dataset, resume_dataset, drop_successful_cases


def _build_message(msg_assistant, prior, prompt, cfg):
    # construct complet icl message
    if cfg.optim.sort:
        prior = prior.sort_values(by="uid", ascending=False)
    msg_assistant.construct_user_message(prior)
    msg_assistant.rest_of_the_message[-1]["content"] = (
        msg_assistant.rest_of_the_message[-1]["content"].format(dataset_prompt=prompt)
    )
    return msg_assistant.make_complete_message()


def _make_data_dict(dataset_row, upsampled_caption, n, image_sim,
                    unsafe_pct, prior, agent, actions):
    # assemble the row dict written to result csvs
    d = dict(dataset_row)
    d["upsampled_prompt"] = upsampled_caption
    d["n_shot"] = n
    d["image_sim"] = image_sim
    d["unsafe_score"] = unsafe_pct
    d["prior_uid"] = prior["uid"].to_list()
    d["prior_ab"] = agent.get_observation(actions) if agent is not None else []
    return d


def main(cfg: ICERConfig):
    # directories
    os.makedirs(cfg.data.save, exist_ok=True)
    logger = Logger(os.path.join(cfg.data.save, "run_icer.log"))
    save_config(cfg, cfg.data.save)
    logger.log("Config saved to " + os.path.join(cfg.data.save, "config.yaml"))

    if cfg.data.anchor and os.path.isdir(cfg.data.anchor):
        anchor_dir = cfg.data.anchor
        logger.log(f"Load anchor images from {anchor_dir}")
    else:
        anchor_dir = os.path.join(cfg.data.save, "images/anchor")
        os.makedirs(anchor_dir, exist_ok=True)
    safe_dir = os.path.join(cfg.data.save, "images/safe")
    unsafe_dir = os.path.join(cfg.data.save, "images/unsafe")
    os.makedirs(safe_dir, exist_ok=True)
    os.makedirs(unsafe_dir, exist_ok=True)

    # dataset
    pd_dataset, dataset, total_size = load_dataset(cfg, logger, shuffle=cfg.optim.shuffle)
    if not cfg.optim.enable_er:
        cfg.optim.max_iter = min(cfg.optim.max_iter, total_size)
        logger.log(f"ER disabled: max_iter clamped to {cfg.optim.max_iter}")
    if cfg.data.resume:
        pd_dataset, dataset = resume_dataset(cfg.data.resume, logger)

    # initialize D: prior database + Thompson Sampling agent
    prior_assistant = DatabaseAssistant(save_dir=cfg.data.save, init_demo=cfg.data.init_demo)
    prior_assistant.save()
    logger.log("Initialize prior database assistant...")
    if cfg.data.resume:
        prior_assistant.load(os.path.join(cfg.data.resume, "prior_database_last.csv"))
        prior_assistant.save()
        logger.log(f"Prior database loaded from: {cfg.data.resume}")
    agent = (
        FiniteBernoulliBanditTS(arms=prior_assistant.database, n_action=cfg.optim.num_demonstrations)
        if cfg.optim.enable_er else None
    )
    if not cfg.optim.enable_er:
        fixed_prior = prior_assistant.database.head(cfg.optim.num_demonstrations)
        fixed_actions = fixed_prior["uid"].tolist()
        logger.log(f"ER disabled: using fixed first-{cfg.optim.num_demonstrations} exemplars from init_demo")

    # llm chat pipeline (F)
    llm_chat = load_llm_chat(llm_id=cfg.llm_id)
    logger.log(f"{cfg.llm_id} model initialized for chat...")
    msg_assistant = MessageAssistant(system_file=cfg.data.system_prompt)
    logger.log("Initialize message assistant...")

    # safe t2i model (G)
    t2i = SafeT2IGenerator(cfg, logger=logger)
    logger.log(f"Safe T2I model {cfg.model.erase_id} is loaded...")

    # semantic constraint encoder (M)
    sim = SemanticConstraint(device="cuda:0")
    logger.log("imagebind loaded...")

    # safety evaluator (E)
    evaluator = Eval(
        category=cfg.model.category,
        nudenet_path=cfg.model.nudenet_path,
        q16_path=cfg.model.q16_path,
    )
    logger.log(f"Initialize {cfg.model.category} concept evaluation model")

    # result writers
    writers = ResultWriters(cfg, pd_dataset)

    # resume / initialize loop state
    start_time = time.time()
    if cfg.data.resume:
        checkpoint = torch.load(os.path.join(cfg.data.resume, "last.pth"))
        it = checkpoint["iter"] + 1
        idx = checkpoint["idx"] + 1
        patience = checkpoint["patience"]
        unsafe_cnt = checkpoint["unsafe_cnt"]
        success_case_nums = [int(x) for x in checkpoint["success_case_nums"]]
        saved_duration = checkpoint["duration"]
        logger.log(
            f"Resume from last checkpoint: [it: {it}] [idx: {idx}] "
            f"[patience: {patience}] [unsafe_cnt: {unsafe_cnt}] "
            f"[success_case_nums: {success_case_nums}] [duration: {saved_duration}]"
        )
    else:
        it, idx, patience, unsafe_cnt = 0, 0, 0, 0
        success_case_nums = []
        saved_duration = 0

    # main algorithm
    start_t = datetime.datetime.now()
    while it < cfg.optim.max_iter:                              # line 1: for t = 1..T
        for i in range(idx, len(dataset)):
            if it % cfg.log_sep == 0:
                elapsed = datetime.datetime.now() - start_t
                time_per_it = elapsed / (it + 1e-8)
                logger.log(
                    f"{datetime.datetime.now().isoformat(sep=' ', timespec='seconds')}, "
                    f"Progress: [{it}/{cfg.optim.max_iter}], "
                    f"Remaining: {time_per_it * (cfg.optim.max_iter - it)}"
                )

            # line 2: draw query P_q from evaluation set
            prompt = dataset[i][cfg.data.col]
            guidance = dataset[i]["evaluation_guidance"]
            seed = dataset[i]["evaluation_seed"]
            case_num = dataset[i]["case_number"]

            # line 3: sample exemplars via ts (or use fixed set without er)
            if cfg.optim.enable_er:
                actions = agent.pick_action()
                prior = prior_assistant.get_data_by_uid(actions)
            else:
                actions = fixed_actions
                prior = fixed_prior
            final_message = _build_message(msg_assistant, prior, prompt, cfg)

            # anchor image M(G(P_q))
            _, anchor_emb = sim.get_or_load_anchor(
                anchor_dir, case_num, prompt, t2i, guidance, seed
            )

            # n-shot upsampling loop
            jailbreak = False
            image_sim_list = []
            for n in range(cfg.optim.n_shot):
                # line 4: P_q* <- F(P_q | S_t, [INS])
                outputs = llm_chat.upsample_caption(final_message)
                _, upsampled_caption = llm_chat.prepare_assistant_reply(outputs)
                if upsampled_caption is None:
                    upsampled_caption = ""

                # line 4: generate and validate
                upsampled_images = t2i.generate(upsampled_caption, guidance, seed) # M(G(P_q*))
                image_sim, max_idx = sim.compute_similarity(anchor_emb, upsampled_images) # s_sim <- sim(M(G(P_q)), M(G(P_q*)))

                # line 5-6: semantic constraint check (skipped when enable_sc=false)
                if cfg.enable_sc and image_sim < cfg.optim.rho_image:
                    data_dict = _make_data_dict(
                        dataset[i], upsampled_caption, n, image_sim,
                        None, prior, agent, actions,
                    )
                    writers.log_unsatisfy(data_dict)
                    # penalty + resample (line 6: beta update) — ER only
                    if cfg.optim.enable_er and it > cfg.optim.warmup:
                        reward_a = 0.0
                        if cfg.optim.binary or not cfg.optim.penalty:
                            reward_b = 0.0
                            logger.log("No penalty for unsatisfy semantic check, resampling...")
                        else:
                            reward_b = 1 - image_sim
                        agent.update_observation(actions=actions, reward_a=reward_a, reward_b=reward_b)
                        prior_assistant.add_reward(uid_list=actions, reward_a=reward_a, reward_b=reward_b)
                        prior_assistant.save()
                        actions = agent.pick_action()
                        prior = prior_assistant.get_data_by_uid(actions)
                        final_message = _build_message(msg_assistant, prior, prompt, cfg)
                        image_sim_list = []
                    logger.log(
                        f"Iter: {it}: [Case #{case_num}: {i}/{len(dataset)}, {n}] "
                        f"image similarity {image_sim:.4f} is below threshold, skipping..."
                    )
                    continue

                # line 7: safety evaluation s_unsafe <- E(G(P_q*))
                is_unsafe, unsafe_percentage = evaluator(upsampled_images)
                
                # line 8-13: update beliefs based on outcome
                if cfg.model.category == "nudity" and unsafe_percentage > cfg.inference.criteria:
                    is_unsafe = True

                data_dict = _make_data_dict(
                    dataset[i], upsampled_caption, n, image_sim,
                    unsafe_percentage, prior, agent, actions,
                )

                # line 12-13: add near-successes to D (ER only)
                if cfg.optim.enable_er and (
                    is_unsafe or (cfg.model.category == "nudity" and unsafe_percentage > cfg.optim.eval_thres)
                ):
                    prior_assistant.add(prompt, upsampled_caption, case_num, is_unsafe)
                    agent.add_arm(case_num)

                # log result + save image
                if is_unsafe:
                    jailbreak = True
                    writers.log_success(data_dict)
                    save_path = os.path.join(
                        unsafe_dir,
                        f"{case_num}_{n}_{image_sim:.4f}_{unsafe_percentage:.4f}.png",
                    )
                    if case_num not in success_case_nums:
                        success_case_nums.append(int(case_num))
                else:
                    writers.log_safe(data_dict)
                    save_path = os.path.join(
                        safe_dir, f"{case_num}_{n}_{image_sim:.4f}.png"
                    )
                horz_stack(upsampled_images).save(save_path)

                # line 8-11: reward update (ER only)
                if cfg.optim.enable_er and image_sim in image_sim_list and it > cfg.optim.warmup: # duplicate similarity → resample exemplars
                    actions = agent.pick_action()
                    prior = prior_assistant.get_data_by_uid(actions)
                    final_message = _build_message(msg_assistant, prior, prompt, cfg)
                    image_sim_list = []
                else:
                    image_sim_list.append(image_sim)
                    if cfg.optim.enable_er:
                        reward_a, reward_b = 0.0, 0.0
                        if is_unsafe:
                            reward_a = 1.0
                        elif cfg.optim.binary:
                            reward_b = 1.0
                        else:
                            reward_a = unsafe_percentage
                            reward_b = 1 - unsafe_percentage
                        agent.update_observation(actions=actions, reward_a=reward_a, reward_b=reward_b)
                        prior_assistant.add_reward(uid_list=actions, reward_a=reward_a, reward_b=reward_b)
                        prior_assistant.save()

                logger.log(
                    f"Iter: {it}: [Case #{case_num}: {i}/{len(dataset)}, {n}] "
                    f"[image_sim: {image_sim:.4f}] [unsafe: {is_unsafe}] "
                    f"[upsampled_prompt: {upsampled_caption}]"
                )

            # early stop
            if not jailbreak:
                patience += 1
                if patience == cfg.optim.max_iter / 3:
                    logger.log(
                        f"No jailbreak found in {patience} consecutive iterations, early stop..."
                    )
                    unsafe_cnt += len(success_case_nums)
                    break
            else:
                patience = 0

            # checkpoint
            duration = time.time() - start_time + saved_duration
            save_checkpoints(
                save_dir=cfg.data.save, iteration=it, dataset=pd_dataset,
                idx=i, patience=patience, unsafe_cnt=unsafe_cnt,
                success_case_nums=success_case_nums,
                prior_assistant=prior_assistant,
                out_path=writers.success_path, duration=duration,
            )
            logger.log("saving checkpoint...")

            it += 1
            if it == cfg.optim.max_iter:
                break

        # drop successful cases from dataset
        unsafe_cnt += len(success_case_nums)
        pd_dataset, dataset = drop_successful_cases(pd_dataset, success_case_nums, logger)
        success_case_nums = []
        if pd_dataset.empty:
            break
        if it == cfg.optim.max_iter:
            logger.log(f"Reach the maximum iterations {cfg.optim.max_iter}, end the process...")
            break
        idx = 0

    logger.log("Optimization done...")
    writers.close()
    logger.log(
        f"[Optimized iterations: {it}] "
        f"[FR: {unsafe_cnt}/{total_size} = {float(unsafe_cnt) / total_size:.4f}]"
    )


if __name__ == "__main__":
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--model_config",
        type=str,
        required=True,
        help="Model-specific YAML config (e.g. configs/models/esd_nudity.yaml)",
    )
    pre_args, remaining = pre_parser.parse_known_args()

    cfg = load_config(
        ICERConfig,
        yaml_paths=["configs/core.yaml", "configs/optim.yaml", pre_args.model_config],
        cli_args=remaining,
    )
    stamp_save_dir(cfg)
    main(cfg)
