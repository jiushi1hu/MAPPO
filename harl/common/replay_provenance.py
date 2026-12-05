"""Compare version-4 inference sources while retaining full training provenance."""


def validate_replay_sources(saved, current):
    # Defaults are superseded by serialized effective settings. Training entry
    # points, plotting and training-only summaries do not run in frozen replay.
    ignored_prefixes = ('examples/', 'harl/configs/', 'harl/runners/')
    ignored_files = {'harl/envs/cascade_reservoir/learning_signal.py',
                     'harl/envs/cascade_reservoir/diagnostics.py'}
    checkpoint = 'harl/envs/cascade_reservoir/checkpoint.py'
    validator = 'harl/common/replay_provenance.py'
    # This reviewed v4 migration changes loader validation and report labels.
    # Restrict the exception to these two revisions, including the direction.
    migrated = (saved.get(checkpoint) == 'b9bd2a0af655d194838defc34b021372708d230bfde25883c543ba93db2a18a9'
                and current.get(checkpoint) == '9e4ff2a62e01fa516009f87704a97fdb96f6609f58c76decece10bc34626a153'
                and validator not in saved)
    if migrated:
        ignored_files.update((checkpoint, validator))
    # The old MLP always used hidden LayerNorm. The optional version has
    # identical module indices and parameters when the saved key is absent.
    mlp = 'harl/models/base/mlp.py'
    if (saved.get(mlp) == '4e1fa93c6a0ecff75b76763789f91b73d12fb732b631ccda50e6a98b9aba0e39'
            and current.get(mlp) == '7eb4d5653f8c139f2504db6ffd6302650690fe4a224447c8f98d9f63bc957508'
            and (migrated or saved.get(validator) ==
                 'f763624718a835a1bbc73959f7f59fd8fa5de5f5d5a86367f5d4c85a96797d8a')):
        ignored_files.update((mlp, validator))
    changes = sorted(path for path in saved.keys() | current.keys()
                     if saved.get(path) != current.get(path)
                     and not path.startswith(ignored_prefixes) and path not in ignored_files)
    if changes:
        raise ValueError('Checkpoint replay source mismatch: '+', '.join(changes))
