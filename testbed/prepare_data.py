"""Downloads the start of two FineWeb GPT-2 token shards (kjj0/fineweb100B-gpt2 on Hugging Face, 42 MB) into
testbed/data/: fineweb_train_000001.slice (header + 19,999,488 tokens) and fineweb_val_000000.slice (header + 999,488).
ob.py builds its top-V vocabulary from these files itself.
usage: python3 testbed/prepare_data.py"""
import os, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://huggingface.co/datasets/kjj0/fineweb100B-gpt2/resolve/main/{}"
out = os.path.join(HERE, "data"); os.makedirs(out, exist_ok=True)
for name, nbytes in [("fineweb_train_000001", 40_000_000), ("fineweb_val_000000", 2_000_000)]:
    print("downloading", name)
    req = urllib.request.Request(URL.format(name + ".bin"), headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req) as r:
        b = r.read()
    assert len(b) == nbytes, f"{name}: got {len(b)} bytes"
    open(os.path.join(out, name + ".slice"), "wb").write(b)
print("wrote", out)
