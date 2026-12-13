"""Prepare Phu's local pilot with the extracted kit and matching CVAT SDK."""
import getpass
import json
import sys
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

KIT = Path(__file__).resolve().parent / "dist" / "A036_Phu"
sys.path.insert(0, str(KIT))
import run
from cvat_sdk import make_client, models
from PIL import Image

HOST = "http://localhost:8080"
PROJECT = "A036 - Semantic Segmentation Pilot"
TASKS = ("A036-PHU-B2", "A036-VANH-B0", "A036-NAM-R5")


def prepare(client, images):
    matches = [p for p in client.projects.list() if p.name == PROJECT]
    if len(matches) > 1:
        raise ValueError("Duplicate projects")
    if matches:
        project = matches[0]
    else:
        labels = json.loads((KIT / "labels.json").read_text("utf8"))
        project = client.projects.create(models.ProjectWriteRequest(
            name=PROJECT, labels=[models.PatchedLabelRequest(**row) for row in labels]))
    print(f"{HOST}/projects/{project.id}", flush=True)
    if {l.name: str(l.type) for l in project.get_labels()} != dict.fromkeys(run.NAMES, "mask"):
        raise ValueError("Unexpected project labels")
    existing = project.get_tasks()
    tasks = {t.name: t for t in existing}
    if len(tasks) != len(existing) or set(tasks) - set(TASKS):
        raise ValueError("Unexpected tasks in pilot project")
    for name in TASKS:
        if name not in tasks:
            tasks[name] = client.tasks.create_from_data(
                spec=models.TaskWriteRequest(name=name, project_id=project.id),
                resources=images, data_params={"image_quality": 100, "sorting_method": "lexicographical"})
        task = tasks[name]
        print(f"{name}  {HOST}/tasks/{task.id}", flush=True)
        frames = task.get_meta().frames
        if [(f.name, f.width, f.height) for f in frames] != [
                (p.name, *Image.open(p).size) for p in images]:
            raise ValueError("Unexpected frames")
    return project, tasks[TASKS[0]]


def main():
    images = sorted((KIT / "pilot").glob("*.jpg"))
    if not 3 <= len(images) <= 5:
        raise ValueError("Expected 3-5 JPEGs in dist/A036_Phu/pilot")
    run.selftest()
    print(HOST, PROJECT, TASKS, [p.name for p in images], flush=True)
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive terminal required")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        token = getpass.getpass("CVAT personal access token (hidden): ").strip()
    if not token:
        return
    with make_client(host=HOST, access_token=token) as client:
        client.organization_slug = ""
        client.config.cache_dir = KIT / "outputs" / "cache"
        project, task = prepare(client, images)
        ann = task.get_annotations()
        if not (ann.shapes or ann.tags or ann.tracks):
            predict = run.load_model(run.read_state(KIT / "best.pt"), "cuda", False)
            run.submit(client, task.id, predict)
        print("B2 shapes:", len(task.get_annotations().shapes), flush=True)
        backup = KIT / f"project-{project.id}-{datetime.now():%Y%m%d-%H%M%S}.zip"
        project.download_backup(backup)
        with zipfile.ZipFile(backup) as archive:
            if not archive.namelist() or archive.testzip() is not None:
                raise ValueError("Invalid backup")
        print("Backup OK", backup)
        for item in project.get_tasks():
            print(item.name, item.id, item.size, len(item.get_annotations().shapes), [j.id for j in item.get_jobs()])


if __name__ == "__main__":
    main()
