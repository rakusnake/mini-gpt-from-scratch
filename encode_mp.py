import multiprocessing as mp
from pathlib import Path
import numpy as np
from tqdm import tqdm
from tokenizer import load_tokenizer

_tok = None

def init_worker(tok_path: str):
    global _tok
    _tok = load_tokenizer(tok_path)

def encode_chunk(chunk: bytes) -> bytes:
    return _tok.encode(chunk, show_progress=False).numpy().astype(np.uint16).tobytes()

def iter_chunks(raw_path: Path, chunk_bytes=2_000_000):
    with raw_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            chunk += f.readline()
            yield chunk

if __name__ == "__main__":
    data_dir = Path("data_2b")
    raw_path = data_dir / "train_raw.bin"
    out_path = data_dir / "train_tokens.bin"
    tmp_path = out_path.with_suffix(".tmp")

    pbar = tqdm(total=raw_path.stat().st_size, desc=out_path.name, unit="B", unit_scale=True)
    with (
        mp.Pool(processes=8, initializer=init_worker, initargs=(str(data_dir / "bpe16k.json"),)) as pool,
        tmp_path.open("wb") as f_out,
    ):
        # imap 按原始块顺序返回结果，不会打乱文本顺序
        for tok_bytes in pool.imap(encode_chunk, iter_chunks(raw_path)):
            f_out.write(tok_bytes)
            pbar.update(2_000_000)  # 近似更新进度
    pbar.close()
    tmp_path.replace(out_path)
