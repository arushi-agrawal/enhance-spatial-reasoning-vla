#!/usr/bin/env python3
"""
Startup script for the Spatial Graph Generation Service
"""

import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

if __name__ == "__main__":
    import uvicorn
    from src.main import app
    
    print("🚀 Starting Spatial Graph Generation Service...")
    print("📡 Service will be available at: http://localhost:8001")
    print("📚 API documentation at: http://localhost:8001/docs")
    print("🔧 Health check at: http://localhost:8001/health")
    print("-" * 50)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )

