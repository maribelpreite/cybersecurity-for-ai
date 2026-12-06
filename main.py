from edge_process import edge_process
from controller_process import controller_process


def main(n_samples=100):
    """Run the edge and controller processes for n samples."""

    for i in range(n_samples):
        sample = edge_process()
        action = controller_process(sample)

        print(f"Sample {i + 1}: {action}")


if __name__ == "__main__":
    main()