from fastapi import APIRouter, HTTPException, status

from src.app.schemas.voice import Task, TaskCreate, TaskReplace, TaskUpdate

router = APIRouter(prefix="/tasks", tags=["tasks"])

tasks: list[dict] = []
next_id = 1


def find_task(task_id: int) -> dict:
    for task in tasks:
        if task["id"] == task_id:
            return task

    raise HTTPException(
        status_code=404,
        detail="Task not found",
    )


@router.get("", response_model=list[Task])
def get_tasks():
    return tasks


@router.post("", response_model=Task, status_code=201)
def create_task(payload: TaskCreate):
    global next_id

    task = {
        "id": next_id,
        "title": payload.title,
        "done": payload.done,
    }

    tasks.append(task)
    next_id += 1

    return task


@router.put("/{task_id}", response_model=Task)
def replace_task(task_id: int, payload: TaskReplace):
    task = find_task(task_id)
    task["title"] = payload.title
    task["done"] = payload.done
    return task


@router.patch("/{task_id}", response_model=Task)
def update_task(task_id: int, payload: TaskUpdate):
    task = find_task(task_id)
    changes = payload.model_dump(exclude_unset=True)

    for field, value in changes.items():
        if value is None:
            raise HTTPException(
                status_code=422,
                detail=f"{field} cannot be null",
            )

    task.update(changes)
    return task


@router.delete("/{task_id}")
def delete_task(task_id: int):
    task = find_task(task_id)
    tasks.remove(task)
    return {"message": "Task deleted successfully"}
