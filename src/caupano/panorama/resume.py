"""Compare the settings that define an epoch-boundary resume."""

from caupano.panorama.compat import RETIRED_OPTIONS


def config_differences(previous, current):
    def training_settings(config):
        return {
            key: value
            for key, value in config.items()
            if key not in {"source_hashes", "epochs"}
            and (key not in RETIRED_OPTIONS or value != RETIRED_OPTIONS[key])
        }

    previous, current = training_settings(previous), training_settings(current)
    missing = object()
    return sorted(
        key
        for key in previous.keys() | current.keys()
        if previous.get(key, missing) != current.get(key, missing)
    )
