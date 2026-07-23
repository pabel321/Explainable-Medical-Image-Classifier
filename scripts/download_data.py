from medmnist import PneumoniaMNIST


def main() -> None:
    for split in ("train", "val", "test"):
        dataset = PneumoniaMNIST(split=split, root="data", download=True, size=28)
        print(f"Downloaded {split}: {len(dataset)} samples")


if __name__ == "__main__":
    main()
