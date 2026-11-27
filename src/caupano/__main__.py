"""CauPano command-line entry points."""

import sys
from importlib import import_module

COMMANDS = {
    "index-data": ("matterport.index", "Index polished ERP Arrow shards"),
    "split-data": ("panorama.splits", "Assign official building splits and find face2 images"),
    "prepare-pairs": ("panorama.prepare", "Align paired Local RGB and ERP data"),
    "prepare-gt": ("matterport.candidates", "Prepare Matterport3D geometry work items"),
    "build-gt": ("matterport.build", "Build camera-local GT boxes and ERP instance maps"),
    "cache-panorama": ("panorama.cache", "Cache Edit-2511 Local image conditions"),
    "train-panorama": ("panorama.train", "Train the Panorama adapter for 15 epochs"),
    "prepare-control": ("control.data", "Compile the full-state Control training pack"),
    "cache-control": ("control.cache", "Cache reference latents, posteriors and regional entity tokens"),
    "train-control": ("control.train", "Train the Flow / Region / Cube / Yaw Control adapter"),
    "prepare-scene": ("observation.workflow", "Bind a local RGB image and its horizontal FOV"),
    "check-scene": ("observation.workflow", "Verify local RGB and FOV against a prepared scene"),
    "observe-2d": ("observation.workflow", "Ground visible instances with Qwen3-VL"),
    "observe-3d": ("observation.workflow", "Estimate metric camera boxes with WildDet3D"),
    "complete-world": ("observation.workflow", "Complete the functional-causal 3D world state"),
    "generate": ("control.inference", "Generate a panorama from local RGB and the completed state"),
}


def main():
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        print("Usage: caupano COMMAND [OPTIONS]\n")
        for command, (_, description) in COMMANDS.items():
            print(f"  {command:18} {description}")
        return
    command = sys.argv.pop(1)
    if command not in COMMANDS:
        raise SystemExit(f"Unknown command {command!r}. Run caupano --help.")
    module = COMMANDS[command][0]
    sys.argv[0] = f"caupano {command}"
    entry = import_module(f"caupano.{module}").main
    return entry(command) if module == "observation.workflow" else entry()


if __name__ == "__main__":
    main()
