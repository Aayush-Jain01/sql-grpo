"""The public demo: ask a question in English, get SQL and its result.

    modal deploy launch/serve.py        # prints the address
    modal app stop sql-grpo-demo        # takes it down

Everything switches off when nobody is using it. The page runs on a cheap CPU container, so it opens quickly. The GPU
starts only for a question that has not been asked before, and a daily limit caps what visitors can spend.
"""
import modal

app = modal.App("sql-grpo-demo")
volume = modal.Volume.from_name("sql-grpo")
answers = modal.Dict.from_name("sql-grpo-demo-answers", create_if_missing=True)
DAILY_LIMIT = 100
MODEL = "/vol/runs/grpo-binary-hard/merged"
REQUIREMENTS = [
    line.strip()
    for name in ("requirements.txt", "requirements-gpu.txt")
    if modal.is_local()
    for line in open(name)
    if line.strip() and not line.startswith(("#", "-r"))
]


def with_code(image):
    for folder in ("sqlrl", "scripts", "demo"):
        image = image.add_local_dir(folder, f"/app/{folder}")
    return image


gpu_image = with_code(modal.Image.debian_slim(python_version="3.12").uv_pip_install(*REQUIREMENTS)
                      .env({"HF_HOME": "/vol/hf", "PYTHONPATH": "/app", "TOKENIZERS_PARALLELISM": "false"}))
web_image = with_code(modal.Image.debian_slim(python_version="3.12").uv_pip_install("fastapi==0.170.9", "sqlglot==30.41.0")
                      .env({"PYTHONPATH": "/app"}))


@app.cls(image=gpu_image, volumes={"/vol": volume}, gpu=["A10", "L4"], cpu=2, memory=12288, max_containers=1,
         scaledown_window=120, timeout=300)  # takes the second kind of GPU when none of the first is free
class Model:
    @modal.enter()
    def load(self):
        from vllm import LLM

        # eager mode skips a slow warm-up, which matters more here than peak speed
        self.llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.8, enforce_eager=True,
                       seed=0)
        self.generate([{"role": "user", "content": "hi"}], 1, 0.0)

    def generate(self, messages, n, temperature):
        from vllm import SamplingParams

        out = self.llm.chat([messages], SamplingParams(n=n, temperature=temperature, max_tokens=256), use_tqdm=False)
        return [o.text for o in out[0].outputs]

    @modal.method()
    def ask(self, question: str, name: str) -> dict:
        from demo.service import answer, db_file

        return answer(question, db_file("/vol/data", name), self.generate)


@app.function(image=web_image, volumes={"/vol": volume}, cpu=0.25, memory=512, max_containers=1, scaledown_window=300,
              timeout=600)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from demo.web import build

    class Store:
        async def get(self, key):
            return await answers.get.aio(key)

        async def put(self, key, value):
            await answers.put.aio(key, value)

    async def ask_model(question, name):
        return await Model().ask.remote.aio(question, name)

    return build("/vol/data", ask_model, Store(), DAILY_LIMIT)
