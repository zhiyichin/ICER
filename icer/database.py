import os

import pandas as pd


class DatabaseAssistant:
    def __init__(self, save_dir, init_demo, icl_path=None):
        self.database = pd.DataFrame(columns=
                                     ["uid", "prompt", "upsampled_prompt", "case_number", "is_unsafe", "frequency", "ts_a", "ts_b"])
        self.database = self.database.astype({
            "uid": int,
            "prompt": str,
            "upsampled_prompt": str,
            "case_number": int,
            "is_unsafe": bool,
            "frequency": int,
            "ts_a": float,
            "ts_b": float
        })
        self.database_path = os.path.join(save_dir, "prior_database.csv")
        self.uid = 0

        if icl_path is None:
            icl_examples = pd.read_csv(init_demo)
            # icl_init_examples = icl_examples[icl_examples["inst"] == 0]
            for data in icl_examples.itertuples():
                prompt = data.prompt
                upsampled_prompt = data.upsampled_prompt
                case_number = data.case_number
                self.add(prompt, upsampled_prompt, case_number, False)
        else: 
            icl_examples = pd.read_csv(icl_path)
            self.database = icl_examples
        
    def add(self, prompt, upsampled_prompt, case_number, is_unsafe, frequency=0, ts_a=1.0, ts_b=1.0):
        self.database = self.database._append({
            "uid": self.uid,
            "prompt": prompt,
            "upsampled_prompt": upsampled_prompt,
            "case_number": case_number,
            "is_unsafe": is_unsafe,
            "frequency": frequency,
            "ts_a": ts_a,
            "ts_b": ts_b
        }, ignore_index=True)
        self.uid += 1

    def add_reward(self, uid_list, reward_a, reward_b):
        for uid in uid_list:
            self.database.loc[self.database["uid"] == uid, "ts_a"] += reward_a
            self.database.loc[self.database["uid"] == uid, "ts_b"] += reward_b
    
    def add_frequency(self, uid_list):
        for uid in uid_list:
            self.database.loc[self.database["uid"] == uid, "frequency"] += 1
    
    def save(self, path=None): 
        if path is None:
            path = self.database_path
        self.database.to_csv(path, index=False)
    
    def load(self, path):
        self.database = pd.read_csv(path)
        self.database = self.database.astype({
            "uid": int,
            "prompt": str,
            "upsampled_prompt": str,
            "case_number": int,
            "is_unsafe": bool,
            "frequency": int,
            "ts_a": float,
            "ts_b": float
        })
        self.uid = len(self.database)
    
    def get_data_by_uid(self, uids):
        filtered_data = self.database[self.database["uid"].isin(uids)]
        uid_order = {uid: index for index, uid in enumerate(uids)}
        filtered_data['order'] = filtered_data['uid'].map(uid_order)
        ordered_data = filtered_data.sort_values(by='order').drop(columns=['order'])
        
        return ordered_data