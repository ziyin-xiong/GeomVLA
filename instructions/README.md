# Instruction files

Point the training launchers to them with
`TRAIN_INSTRUCTIONS` and `VAL_INSTRUCTIONS`.

Two layouts are accepted. A plain JSON list indexed by the zarr dataset's
`instr_id`:

```json
[
  "open the drawer",
  "move the red block to the slider"
]
```

or an explicit id table (used by the scene-trajectory datasets and RoboTwin2):

```json
{
  "instructions": [
    {"instruction_id": 0, "text": "open the drawer"},
    {"instruction_id": 1, "text": "move the red block to the slider"}
  ]
}
```

The default expected locations are documented in the top-level README.
