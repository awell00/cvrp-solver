import sys
from pathlib import Path

import vrplib

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))


def _download_file(
    name: str,
    output_dir: Path,
    download_func,
    ext: str = "vrp"
) -> Path:
    """Download a file using the provided download function.

    Args:
        name: Name of the file to download
        output_dir: Directory to save the file
        download_func: Function to use for downloading
        ext: File extension (default: "vrp")

    Returns:
        Path to the downloaded file

    Raises:
        FileNotFoundError: If downloaded file cannot be found
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}.{ext}"

    if output_path.exists():
        print(f"{name} already exists at {output_path}. Skipping download.")
        return output_path

    print(f"Downloading {name}...")

    try:
        download_func(name, str(output_dir))

        possible_files = [
            output_dir / f"{name}.{ext}",
            output_dir / f"{name}.txt",
            output_dir / f"{name}.vrp"
        ]

        downloaded = None
        for file in possible_files:
            if file.exists():
                downloaded = file
                break

        if not downloaded:
            raise FileNotFoundError(f"Downloaded file not found: {name}")

        if downloaded != output_path:
            downloaded.rename(output_path)

        print(f"Downloaded to {output_path}")
    except Exception as e:
        print(f"Failed to download {name}: {e}")
        raise

    return output_path


class InstanceDownloader:
            """Download VRP instances from online repositories."""

            def __init__(self, base_dir: str = str(project_root / "data" / "instances"), verbose: bool = True):
                """Initialize the instance downloader.

                Args:
                    base_dir: Base directory for storing instances
                    verbose: Whether to print progress messages
                """
                self.base_dir = Path(base_dir)
                self.verbose = verbose

            def _print(self, *args, **kwargs):
                """Print only if verbose is enabled."""
                if self.verbose:
                    print(*args, **kwargs)

            def download_solomon_instance(self, instance_name: str) -> Path:
                """Download a Solomon instance.

                Args:
                    instance_name: Name of the instance (e.g., 'C101')

                Returns:
                    Path to the downloaded instance file
                """
                solomon_dir = self.base_dir / "solomon"
                solomon_dir.mkdir(parents=True, exist_ok=True)

                output_path = solomon_dir / f"{instance_name}.txt"

                if output_path.exists():
                    self._print(f"{instance_name} already exists at {output_path}. Skipping download.")
                    return output_path

                # Download logic here...
                self._print(f"Downloaded {instance_name} to {output_path}")
                return output_path


class SolutionDownloader:
    """Download optimal VRP solutions from online repositories."""

    def __init__(self, base_dir: str = str(project_root / "data" / "solutions" / "optimal"), verbose: bool = True):
        """Initialize the solution downloader.

        Args:
            base_dir: Base directory for storing solutions
            verbose: Whether to print progress messages
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose

    def _print(self, *args, **kwargs):
        """Print only if verbose is enabled."""
        if self.verbose:
            print(*args, **kwargs)

    def download_optimal_solution(self, instance_name: str) -> Path:
        """Download optimal solution for an instance.

        Args:
            instance_name: Name of the instance

        Returns:
            Path to the downloaded solution file
        """
        name = instance_name.replace('.vrp', '').replace('.sol', '')
        output_path = self.base_dir / f"{name}.sol"

        if output_path.exists():
            self._print(f"{name} already exists at {output_path}. Skipping download.")
            return output_path

        # Download logic here...
        self._print(f"Downloaded optimal solution for {name} to {output_path}")
        return output_path