"""Compare host Rust inference with the fixed-topology Thumb numerical port."""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "target" / "virtual_mcu"
TARGETS = {
    "cortex-m0": ["--target=thumbv6m-none-eabi", "-mfloat-abi=soft"],
    "cortex-m4": ["--target=thumbv7em-none-eabihf", "-mfpu=fpv4-sp-d16"],
    "cortex-m7": ["--target=thumbv7em-none-eabihf", "-mfpu=fpv5-d16"],
}


def run(*args):
    return subprocess.check_output(args, cwd=ROOT).decode().strip()


def linker():
    if path := shutil.which("ld.lld"):
        return path
    host = next(line.split()[1] for line in run("rustc", "-vV").splitlines()
                if line.startswith("host:"))
    return Path(run("rustc", "--print", "sysroot")) / "lib/rustlib" / host / "bin/gcc-ld/ld.lld"


def literal(x):
    # Rust emits shortest round-trip decimal f32. Recover the precise f32
    # before printing a hexadecimal C literal.
    return struct.unpack("<f", struct.pack("<f", x))[0].hex() + "f"


def pair(values):
    x, y = values
    return "{" + literal(x) + "," + literal(y) + "}"


def model(data):
    first, _, last, _ = data["layers"]
    if [layer["type"] for layer in data["layers"]] != ["dense", "relu", "dense", "relu"]:
        raise ValueError("Expected two dense layers with ReLU")
    a, b = first["weights"]
    c, = last["weights"]
    x, y = first["bias"]
    z, = last["bias"]

    def neuron(w, bias):
        return "{" + pair(w) + "," + literal(bias) + "}"

    scales = [literal(layer[key]) for layer in (first, last)
              for key in ("weight_scale", "output_scale")]
    return "{" + ",".join([literal(data["input_scale"]),
                           "{" + neuron(a, x) + "," + neuron(b, y) + "}",
                           neuron(c, z), *scales]) + "}"


def fixtures():
    cargo = ["cargo", "run", "--locked", "--offline", "--quiet", "--release"]
    path = ROOT / "examples/model.json"
    fixed = json.loads(path.read_text())
    fitted = json.loads(run(*cargo, "--bin", "calibrate", "--", path,
                            "examples/calibration.json"))
    profile = json.loads(run(*cargo, "--example", "sensor_profile", "--", "--fine"))
    rows = profile["samples"]
    if profile["schema"] != 1 or len(rows) != 4096:
        raise ValueError("Expected sensor_profile schema 1 and 4096 input pairs")
    inputs = ",\n".join(pair(row["input"]) for row in rows)
    (OUT / "fixtures.h").write_text(
        "static const struct model models[2] = {" + model(fixed) + "," + model(fitted)
        + "};\nstatic const float inputs[][2] = {\n" + inputs + "\n};\n")
    return rows


def compile_object(cpu, name):
    path = OUT / f"{name}-{cpu}.o"
    run("clang", "-std=c11", "-Oz", "-Wall", "-Wextra", "-Werror",
        "-mthumb", f"-mcpu={cpu}", *TARGETS[cpu], "-ffreestanding",
        "-ffp-contract=off", "-I", OUT, "-c", HERE / f"{name}.c", "-o", path)
    return path


def compare(rows, actual):
    if len(actual) != 8 * len(rows):
        raise ValueError(f"Expected {8 * len(rows)} bytes, got {len(actual)}")
    for i, row in enumerate(rows):
        for j, key in enumerate(("fixed", "calibrated")):
            offset = 8 * i + 4 * j
            got = actual[offset:offset + 4]
            expected = struct.pack("<f", row[key])
            if expected != got:
                raise ValueError(f"Mismatch at {row['input']} ({key}), "
                                 f"Rust {expected.hex()}, Thumb {got.hex()}")


def main():
    os.environ["PATH"] += os.pathsep + str(Path.home() / ".cargo/bin")
    OUT.mkdir(parents=True, exist_ok=True)
    qemu = shutil.which("qemu-arm-static") or "qemu-arm"
    for tool in ("rustc", "clang", qemu):
        print(run(tool, "--version").splitlines()[0])
    rows = fixtures()
    objects = {}
    for cpu in TARGETS:
        obj = objects[cpu] = compile_object(cpu, "kernel")
        sections = run("llvm-size", "-A", obj).splitlines()
        size = next(line.split()[1] for line in sections if line.startswith(".text "))
        helpers = [line.split()[-1] for line in run("llvm-nm", "-u", obj).splitlines()]
        print(f"{cpu} kernel .text {size} bytes, unresolved: {', '.join(helpers) or 'none'}")

    cpu = "cortex-m7"
    elf = OUT / "probe.elf"
    run(linker(), "-static", "-e", "_start", objects[cpu],
        compile_object(cpu, "runner"), "-o", elf)
    actual = subprocess.check_output([qemu, "-cpu", cpu, elf])
    compare(rows, actual)
    print(f"{cpu} QEMU user mode matched {len(rows) * 2} Rust outputs bit for bit")


if __name__ == "__main__":
    main()
