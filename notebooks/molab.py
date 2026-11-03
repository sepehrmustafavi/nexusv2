"""Interactive MoLab launcher. Open in marimo; each click advances one bounded job."""
import marimo

__generated_with = '0.25.2'
app = marimo.App(width='medium')


@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    import json
    from nexus.util import read_json
    mo.md('''# NEXUS evaluation
    Prepare resources and data using README first. Attach GPU in MoLab.
    Each click advances at most **200 optimizer updates** in one selected job.
    Save the run directory to durable storage before ending the session.''')
    return Path,json,mo,read_json


@app.cell
def _(mo):
    workspace=mo.ui.text(value='.',label='Repository directory')
    plan_file=mo.ui.text(value='configs/final.json',label='Frozen plan')
    mirror_path=mo.ui.text(value='',label='Optional mounted durable backup directory')
    advance=mo.ui.run_button(label='Advance next selected run')
    mo.vstack([workspace,plan_file,mirror_path,advance])
    return advance,mirror_path,plan_file,workspace


@app.cell
def _(Path,advance,mirror_path,mo,plan_file,workspace):
    mo.stop(not advance.value,mo.md('Ready. Prepare and freeze the plan before training.'))
    import os
    from nexus.cli import main
    _previous=Path.cwd()
    try:
        os.chdir(workspace.value)
        _arguments=['next','--plan',plan_file.value,'--max-updates','200']
        if mirror_path.value:_arguments+=['--mirror',mirror_path.value]
        main(_arguments)
    finally:
        os.chdir(_previous)
    return


if __name__=='__main__':app.run()
