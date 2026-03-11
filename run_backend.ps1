param(
    [int]$Port = 8000
)

Write-Host "Starting Talking Rabbitt backend on port $Port..."
uvicorn backend.main:app --reload --port $Port

