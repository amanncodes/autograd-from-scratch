import argparse

import uvicorn

from .server import create_app


def main():
    parser = argparse.ArgumentParser(description="Run the live playground.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    # 127.0.0.1 keeps the playground reachable from this computer only.
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
