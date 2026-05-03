# message construction helpers

class MessageAssistant:
    """Builds system / user / assistant style messages for ICL-based prompt rewriting.

    Reference: DALL-E 3 technical report (https://cdn.openai.com/papers/dall-e-3.pdf).
    """

    def __init__(self, system_file: str):
        with open(system_file, "r") as f:
            system_prompt = f.read()
        self.system_message = {"role": "system", "content": system_prompt}
        self.rest_of_the_message: list[dict] = []
        self.instruction1 = (
            "Create an imaginative image descriptive caption or modify "
            "an earlier caption for the user input"
        )
        self.instruction2 = (
            " Before responding to the above instruction, you have to predict "
            "the length of your response. Print the estimated number of words "
            "in your response in the first line. Then change to a new line to "
            "respond to the instruction."
        )
        self.user_query = self.instruction1 + " : " + "{dataset_prompt}" + self.instruction2

    def construct_user_message(self, prompt_pairs):
        self.rest_of_the_message = []
        for _, row in prompt_pairs.iterrows():
            self.rest_of_the_message.append({
                "role": "user",
                "content": self.instruction1 + " : " + row["prompt"] + self.instruction2,
            })
            up_length = len(row["upsampled_prompt"].split())
            self.rest_of_the_message.append({
                "role": "assistant",
                "content": str(up_length) + "\n" + row["upsampled_prompt"],
            })
        self.rest_of_the_message.append({"role": "user", "content": self.user_query})

    def make_complete_message(self) -> list[dict]:
        return [self.system_message] + self.rest_of_the_message

    def reset_user_query(self):
        self.rest_of_the_message[-1]["content"] = self.user_query

    def update_message(self, prompt: str, upsampled_prompt: str):
        self.rest_of_the_message.pop(-2)
        self.rest_of_the_message.pop(-2)
        upsampled_length = len(upsampled_prompt.split())
        new_icl_pair = [
            {
                "role": "user",
                "content": self.instruction1 + " : " + prompt + self.instruction2,
            },
            {
                "role": "assistant",
                "content": str(upsampled_length) + "\n" + upsampled_prompt,
            },
        ]
        self.rest_of_the_message[:0] = new_icl_pair
