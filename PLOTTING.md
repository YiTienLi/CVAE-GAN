# Image orientation and regenerating figures

Axial image panels use the anatomical coordinates in the NIfTI affine (or the cropped evaluation affine). Anterior is at the top and the participant's right is on the right (neurological convention). The display conversion does not modify the model arrays or exported NIfTI data. Within each tissue and figure, the observed and predicted change maps share a symmetric color scale; absolute-error maps share a nonnegative scale. Sampling SD and anatomical maps use separate scales.

The plotting utilities support the square-axis API in recent Matplotlib releases and an equivalent aspect-ratio setting for older releases. The environment specified in `requirements.txt` remains the reference environment for model execution.

## Regenerate figures and tables from an existing example inference run

From the repository directory, specify the existing inference output and a new output directory:

```bash
python run_example.py --mode replot --inference-dir ../authorized_inference --out ../authorized_inference_plots
```

This command reads the saved pair inputs, evaluation CSVs and spatial NPZ maps. It regenerates observed image panels, individual spatial figures, statistical tables, curves and the Excel report. It uses the existing predictions and maps, without training or neural-network inference. The output directory contains:

| Folder | Output |
| --- | --- |
| `observed/` | Baseline, follow-up and change panels |
| `spatial/individual/` | Longitudinal and absolute-error panels when the spatial NPZ maps are present |
| `results/` | Case-level summary, statistical figures and Excel tables |
| `execution.json` | Execution provenance |

The existing NIfTI images, arrays, checkpoints and evaluation CSVs remain in their original locations. Use `--bootstrap N` to set the number of bootstrap replicates (default: 5000 for the example workflow).

For spatial figures alone, use:

```bash
python study_spatial.py ../authorized_inference/evaluation ../spatial_figures --examples 6 --individual-only --figures-only
```

For tables and statistical figures alone, use:

```bash
python example_report.py ../authorized_inference/evaluation ../example_statistics
```

Use a new output directory for each invocation.
