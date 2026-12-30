import subprocess
import sys

from biograph.retrieve.embed import HashingEmbedder


def test_vectors_are_unit_length():
    vector = HashingEmbedder(64).encode(["aspirin inhibits PTGS1"])[0]
    assert abs(sum(value * value for value in vector) ** 0.5 - 1.0) < 1e-6


def test_identical_text_gives_identical_vectors():
    embedder = HashingEmbedder(64)
    first, second = embedder.encode(["same text", "same text"])
    assert first == second


def test_empty_text_does_not_crash():
    assert len(HashingEmbedder(16).encode([""])[0]) == 16


def test_hashing_is_stable_across_processes():
    """Python randomises str hashing per process; the embedder must not."""
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "from biograph.retrieve.embed import HashingEmbedder;"
        "print(HashingEmbedder(8).encode(['aspirin PTGS1'])[0])"
    )
    runs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       check=True, env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"}).stdout
        for seed in ("0", "1", "2")
    }
    assert len(runs) == 1
