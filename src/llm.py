"""Local llama.cpp experiments. No external API or saved dialogue prompts."""

import json
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib.request import ProxyHandler, Request, build_opener

from src.data import NONE
from src.prices import extended


@contextmanager
def local_model(path, cpu=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    http = build_opener(ProxyHandler({}))
    cmd = [
        "llama-server",
        "-m",
        str(path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "4096",
        "-np",
        "1",
        "-ngl",
        "0" if cpu else "99",
        "--no-webui",
        "--log-disable",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError("llama-server could not load model")
            try:
                with http.open(url + "/health", timeout=2) as res:
                    if res.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("llama-server did not start")

        def complete(prompt):
            data = json.dumps(
                {
                    "prompt": prompt,
                    "temperature": 0,
                    "n_predict": 18,
                    "stop": ["\n", "<|im_end|>"],
                }
            ).encode()
            req = Request(
                url + "/completion", data, {"Content-Type": "application/json"}
            )
            with http.open(req, timeout=120) as res:
                return json.load(res)["content"].strip()

        yield complete
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def ask(complete, row, numbered, examples):
    options = list(dict.fromkeys(s.text for s in extended(row)))
    if numbered and not options:
        return NONE, False
    task = (
        "Определи максимальную цену, которую покупатель сам предложил или назвал своим бюджетом. "
        "Исключи цены продавца, отклонённые цены, скидки, доставку и доплату. "
        "Если предложения покупателя нет, ответь NONE. "
    )
    task += (
        "Ответь только номером варианта или NONE."
        if numbered
        else "Скопируй только цену из реплики покупателя дословно с валютой или ответь NONE."
    )
    if examples:
        task += "\nПродавец: За 9000 отдам. Покупатель: Дорого. Ответ: NONE."
        task += "\nПокупатель: За 8к заберу. Доставка 300? "
        task += "Варианты: 1) 8к 2) 300. Ответ: 1." if numbered else "Ответ: 8к."
    dialogue = "\n".join(
        ("Продавец: " if m["side"] else "Покупатель: ") + m["text"]
        for m in row["messages"]
    )
    if numbered:
        dialogue += "\nВарианты: " + " ".join(
            f"{i}) {s}" for i, s in enumerate(options, 1)
        )
    prompt = f"<|im_start|>system\n{task}<|im_end|>\n<|im_start|>user\n{dialogue}<|im_end|>\n<|im_start|>assistant\n"
    value = complete(prompt)
    if value == NONE:
        return NONE, False
    if numbered:
        if value in {str(i) for i in range(1, len(options) + 1)}:
            return options[int(value) - 1], False
    elif value and any(not m["side"] and value in m["text"] for m in row["messages"]):
        return value, False
    return NONE, True
