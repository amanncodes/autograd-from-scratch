"""Compare sine and ReLU networks: python examples/siren.py"""

from autograd_from_scratch.app.siren_lab import LIMIT, SirenLab


def main():
    for target in ("face", "rings", "checks", "curve"):
        lab = SirenLab(target)
        lab.advance(LIMIT)
        state = lab.snapshot()
        print(f"{target:<7} error after {state['step']} steps: "
              f"sine {state['siren']['error']:.5f}, ReLU {state['relu']['error']:.5f}")


if __name__ == "__main__":
    main()
