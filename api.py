from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import os
import shutil
from tempfile import NamedTemporaryFile

from analyzer import ImageAnalyzer

app = FastAPI(
    title="Image Analyzer API",
    description="API for OCR, Object Detection, and Gemini Vision",
    version="1.0.0"
)

# Initialize a global analyzer
analyzer = ImageAnalyzer()

@app.get("/")
def health_check():
    return {"status": "online", "message": "Image Analyzer API is running."}

@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    skip_ocr: bool = False,
    skip_vision: bool = False
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    # Save the uploaded file temporarily
    try:
        suffix = os.path.splitext(file.filename)[1]
        if not suffix:
            suffix = ".jpg" # Default to jpg if no extension provided
            
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save file: {e}")
    finally:
        file.file.close()

    try:
        # Run analysis
        results = analyzer.analyze(temp_path, skip_ocr=skip_ocr, skip_vision=skip_vision)
        
        if not results.get("success"):
            return JSONResponse(status_code=500, content=results)
            
        # Clean up any non-serializable objects or large raw responses if needed
        if "vision" in results and results["vision"]:
            results["vision"].pop("raw_response", None)
            
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")
    finally:
        # Cleanup temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
