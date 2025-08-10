from main_flow import main_classic, main_trivia, main_chef, main_science
from image_comp import compress_image, decompress_image
from fastapi import FastAPI, HTTPException, Form
from pydantic import BaseModel, EmailStr
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, UploadFile, Request, HTTPException, status, Form, Query
from datetime import datetime
import json
import os
import uuid
from transformers import PegasusForConditionalGeneration, PegasusTokenizer
import torch
from fastapi.responses import JSONResponse, StreamingResponse
from pathlib import Path
import shutil
from zipfile import ZipFile
from typing import List
import aiofiles
from zip_handling import extract_zip, delete_file, apply_to_images_in_dir, delete_all_files_in_dir
from data_generator import generate_general_purpose_data
import pandas as pd
import io
import smtplib
import random
import string
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

USER_FILE = "users.json"

if os.path.exists(USER_FILE):
    with open(USER_FILE, "r") as f:
        try:
            user_db = json.load(f)
        except json.JSONDecodeError:
            user_db = {}
else:
    user_db = {}
    with open(USER_FILE, "w") as f:
        json.dump(user_db, f, indent=4)


class User(BaseModel):
    username: EmailStr
    password: str


def save_users():
    with open(USER_FILE, "w") as f:
        json.dump(user_db, f, indent=4)


def send_verification_email(email: str, token: str):
    verification_link = f"https://yearly-notable-newt.ngrok-free.app/verify?email={email}&token={token}"
    body = f"Please verify your email by clicking this link: {verification_link}"

    # Setup your SMTP details here:
    smtp_server = "smtp.gmail.com"
    smtp_port = 587
    smtp_user = "techscope2025il@gmail.com"
    smtp_pass = "gpmo dfey iktj gbin"

    msg = MIMEText(body)
    msg["Subject"] = "Email Verification"
    msg["From"] = smtp_user
    msg["To"] = email

    try:
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
    except Exception as e:
        print(f"Failed to send email: {e}")


@app.post("/signup")
def signup(user: User):
    if user.username in user_db:
        raise HTTPException(status_code=400, detail="Username already exists.")

    verification_token = str(uuid.uuid4())
    user_db[user.username] = {
        "password": user.password,
        "verified": False,
        "verification_token": verification_token
    }
    save_users()

    send_verification_email(user.username, verification_token)

    return JSONResponse(content={"message": "User registered successfully. Please check your email to verify your account."})


@app.get("/verify")
def verify_email(email: EmailStr = Query(...), token: str = Query(...)):
    user = user_db.get(email)
    if not user:
        raise HTTPException(status_code=400, detail="Invalid email.")

    if user.get("verified"):
        return JSONResponse(content={"message": "Email already verified."})

    if user.get("verification_token") == token:
        user_db[email]["verified"] = True
        user_db[email]["verification_token"] = ""
        save_users()
        return JSONResponse(content={"message": "Email verified successfully!"})
    else:
        raise HTTPException(status_code=400, detail="Invalid verification token.")

@app.post("/login")
def login(user: User):
    stored_user = user_db.get(user.username)
    if not stored_user:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    
    if stored_user["password"] != user.password:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    
    if not stored_user.get("verified", False):
        raise HTTPException(status_code=403, detail="Email not verified. Please verify your email before logging in.")
    
    return JSONResponse(content={"message": f"Welcome back, {user.username}!"})


class ChatMessage(BaseModel):
    message: str
CHAT_LOG_FILE = "chat_memory.json"

if not os.path.exists(CHAT_LOG_FILE):
    with open(CHAT_LOG_FILE, "w") as f:
        json.dump([], f)


class ChatMessage(BaseModel):
    message: str


@app.post("/agent-go/chat")
async def agent_go_chat(chat: ChatMessage):
    try:
        if not chat.message:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Message is required"
            )

        ai_response = main_classic(chat.message)

        entry = {
            "username": "",
            "user_message": chat.message,
            "ai_response": ai_response,
            "timestamp": datetime.now().isoformat()
        }

        with open(CHAT_LOG_FILE, "r") as f:
            history = json.load(f)

        history.append(entry)

        with open(CHAT_LOG_FILE, "w") as f:
            json.dump(history, f, indent=2)

        return entry

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat message: {str(e)}"
        )


@app.post("/agent-go/chat/classic")
async def agent_go_chat(chat: ChatMessage):
    try:
        if not chat.message:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Message is required"
            )

        ai_response = main_classic(chat.message)

        entry = {
            "username": "",
            "user_message": chat.message,
            "ai_response": ai_response,
            "timestamp": datetime.now().isoformat()
        }

        with open(CHAT_LOG_FILE, "r") as f:
            history = json.load(f)

        history.append(entry)

        with open(CHAT_LOG_FILE, "w") as f:
            json.dump(history, f, indent=2)

        return entry

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat message: {str(e)}"
        )


@app.post("/agent-go/chat/trivia")
async def agent_go_chat(chat: ChatMessage):
    try:
        if not chat.message:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Message is required"
            )

        ai_response = main_trivia(chat.message)

        entry = {
            "username": "",
            "user_message": chat.message,
            "ai_response": ai_response,
            "timestamp": datetime.now().isoformat()
        }

        with open(CHAT_LOG_FILE, "r") as f:
            history = json.load(f)

        history.append(entry)

        with open(CHAT_LOG_FILE, "w") as f:
            json.dump(history, f, indent=2)

        return entry

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat message: {str(e)}"
        )
    
@app.post("/agent-go/chat/cooking")
async def agent_go_chat(chat: ChatMessage):
    try:
        if not chat.message:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Message is required"
            )

        ai_response = main_chef(chat.message)

        entry = {
            "username": "",
            "user_message": chat.message,
            "ai_response": ai_response,
            "timestamp": datetime.now().isoformat()
        }

        with open(CHAT_LOG_FILE, "r") as f:
            history = json.load(f)

        history.append(entry)

        with open(CHAT_LOG_FILE, "w") as f:
            json.dump(history, f, indent=2)

        return entry

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat message: {str(e)}"
        )
    


@app.post("/agent-go/chat/science")
async def agent_go_chat(chat: ChatMessage):
    try:
        if not chat.message:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Message is required"
            )

        ai_response = main_science(chat.message)

        entry = {
            "username": "",
            "user_message": chat.message,
            "ai_response": ai_response,
            "timestamp": datetime.now().isoformat()
        }

        with open(CHAT_LOG_FILE, "r") as f:
            history = json.load(f)

        history.append(entry)

        with open(CHAT_LOG_FILE, "w") as f:
            json.dump(history, f, indent=2)

        return entry

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat message: {str(e)}"
        )
    
class ChatRequest(BaseModel):
    prompt: str

class ChatResponse(BaseModel):
    text: str

@app.post("/docsx/chat/prompt", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    from docsx import get_response
    user_prompt = request.prompt
    response_text = get_response(user_prompt)
    return ChatResponse(text=response_text)

@app.post('/docsx/chat/rephrase', response_model=ChatResponse)
async def phrase_endpoint(request: ChatRequest):
    from docsx import rephrase
    user_prompt = request.prompt
    print("Received:", user_prompt)
    response_text = rephrase(user_prompt)
    print("Sending back:", response_text)
    return ChatResponse(text=response_text)

UPLOAD_DIR = Path("uploads")
EXTRACT_DIR = Path("extracted")

UPLOAD_DIR.mkdir(exist_ok=True)
EXTRACT_DIR.mkdir(exist_ok=True)

UPLOAD_DIRECTORY = "uploaded_zips"
COMPRESSED_DIR = "compressed_zips"

os.makedirs(COMPRESSED_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIRECTORY, exist_ok=True)

@app.post("/upload-zip")
async def upload_zip(file: UploadFile = File(...), username: str = Form(...)):
    if not username:
        raise HTTPException(status_code=400, detail="Username is required.")

    user_upload_path = os.path.join(UPLOAD_DIRECTORY, username)
    os.makedirs(user_upload_path, exist_ok=True)

    zip_base_name = os.path.splitext(file.filename)[0]

    compressed_root_dir = f"{user_upload_path}_compressed"
    zip_named_output_dir = os.path.join(compressed_root_dir, zip_base_name)
    os.makedirs(zip_named_output_dir, exist_ok=True)

    zip_path = os.path.join(user_upload_path, file.filename)
    try:
        async with aiofiles.open(zip_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)

        temp_dir = os.path.join(user_upload_path, 'temp')
        extract_zip(zip_path=zip_path, extract_to=temp_dir)

        delete_file(file_path=zip_path)

        for filename in os.listdir(temp_dir):
            image_path = os.path.join(temp_dir, filename)
            if os.path.isfile(image_path):
                dummy_dir = os.path.join(zip_named_output_dir, os.path.splitext(filename)[0])
                os.makedirs(dummy_dir, exist_ok=True)
                compress_image(image_path=image_path, save_dir=dummy_dir)

        delete_all_files_in_dir(temp_dir)

        return JSONResponse(content={
            "message": f"Zip '{file.filename}' uploaded and processed successfully for user '{username}'.",
            "output_dir": f"{username}_compressed/{zip_base_name}/"
        }, status_code=200)

    except Exception as e:
        if os.path.exists(zip_path):
            os.remove(zip_path)
        print(f"Error uploading zip: {e}")
        raise HTTPException(status_code=500, detail=f"Error during upload: {str(e)}")



class UserRequest(BaseModel):
    username: str

@app.post("/list-files", response_model=List[str])
def list_files(user: UserRequest):
    base_dir = "uploaded_zips" 
    
    user_folder_path = os.path.join(base_dir, f"{user.username}_compressed")

    if not os.path.isdir(user_folder_path):
        return []

    filenames = [
        name for name in os.listdir(user_folder_path)
        if os.path.isdir(os.path.join(user_folder_path, name))
    ]

    return filenames

class DownloadRequest(BaseModel):
    username: str
    file_name: str

from fastapi.responses import FileResponse
import shutil
import tempfile

@app.post("/download_zip")
async def download_zip(request: DownloadRequest):
    base_dir = os.path.join('uploaded_zips', request.username + "_compressed", request.file_name)

    if not os.path.isdir(base_dir):
        print(base_dir)
        raise HTTPException(status_code=404, detail=f"Folder not found: {base_dir}")

    temp_output_dir = tempfile.mkdtemp()

    try:
        for folder_name in os.listdir(base_dir):
            folder_path = os.path.join(base_dir, folder_name)
            if os.path.isdir(folder_path):
                output_subdir = os.path.join(temp_output_dir, folder_name)
                os.makedirs(output_subdir, exist_ok=True)
                decompress_image(dir=folder_path, save_dir=output_subdir)

        zip_path = os.path.join(tempfile.gettempdir(), f"{request.file_name}_decompressed.zip")
        shutil.make_archive(zip_path[:-4], 'zip', temp_output_dir)

        return FileResponse(
            path=zip_path,
            filename=f"{request.file_name}_decompressed.zip",
            media_type='application/zip',
        )
    finally:
        shutil.rmtree(temp_output_dir, ignore_errors=True)

API_KEY_FILE = "keys.json"

    
class APIKeyInput(BaseModel):
    apiKey: str

@app.post("/validate-key")
async def validate_key(payload: APIKeyInput):
    try:
        if not os.path.exists(API_KEY_FILE):
            return {"valid": False, "detail": "No keys exist."}

        with open(API_KEY_FILE, "r") as f:
            keys = json.load(f)

        valid_keys = {entry["apiKey"] for entry in keys}
        is_valid = payload.apiKey in valid_keys

        return {"valid": is_valid}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Validation error: {str(e)}")
    
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import pickle
import numpy as np
from sklearn.decomposition import IncrementalPCA

class VectorsPayload(BaseModel):
    vectors: list[list[float]]
    session_key: str
    n_components: int = 50
    batch_size: int = None

@app.post('/push-vectors')
def push_vectors(payload: VectorsPayload):
    os.makedirs(payload.session_key, exist_ok=True)
    pca_path = os.path.join(payload.session_key, "pca.pkl")
    vectors_path = os.path.join(payload.session_key, "vectors.npy")
    X = np.array(payload.vectors)

    if X.ndim != 2:
        raise HTTPException(status_code=400, detail="Vectors must be a 2D list")

    n_features = X.shape[1]
    n_samples = X.shape[0]
    max_components = min(n_features, n_samples)

    n_components = min(payload.n_components, max_components)
    batch_size = payload.batch_size or None

    if os.path.exists(pca_path):
        with open(pca_path, 'rb') as f:
            pca = pickle.load(f)
        print(f"Loaded existing PCA from {pca_path}")
    else:
        pca = IncrementalPCA(n_components=n_components, batch_size=batch_size)
        print(f"Created new PCA model with n_components={n_components}")

    pca.partial_fit(X)

    with open(pca_path, 'wb') as f:
        pickle.dump(pca, f)
    print(f"PCA model saved to {pca_path}")

    transformed = pca.transform(X)
    np.save(vectors_path, transformed)
    print(f"Compressed vectors saved to {vectors_path}")

    return {
        "status": "success",
        "message": "PCA model updated",
        "components": pca.n_components_ if hasattr(pca, 'n_components_') else n_components
    }

class PullPayload(BaseModel):
    session_key: str

@app.post('/pull-vectors')
async def pull_vectors(payload: PullPayload):
    vectors_path = os.path.join(payload.session_key, "vectors.npy")

    if not os.path.exists(vectors_path):
        raise HTTPException(status_code=404, detail="No vectors found for this session_key")

    try:
        vectors = np.load(vectors_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load vectors: {str(e)}")

    return {"vectors": vectors.tolist()} 


DATA_FILE = "disk_data.json"

class DiskSpaceRequest(BaseModel):
    username: str
    action: str = "get"
    used_gb: float | None = None

DEFAULT_DISK_SPACE = {
    "total_gb": 100,
    "used_gb": 0
}

def read_disk_data():
    if not os.path.exists(DATA_FILE):
        return {}
    with open(DATA_FILE, "r") as f:
        return json.load(f)

def write_disk_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

@app.post("/disk-space")
async def handle_disk_space(req: DiskSpaceRequest):
    data = read_disk_data()

    if req.username not in data:
        if req.action == "get":
            return DEFAULT_DISK_SPACE
        elif req.action == "update":
            data[req.username] = DEFAULT_DISK_SPACE.copy()

    if req.action == "get":
        return data[req.username]

    elif req.action == "update":
        if req.used_gb is None:
            return {"error": "used_gb is required for update"}
        data[req.username]["used_gb"] = req.used_gb
        write_disk_data(data)
        return {"message": "Disk space updated", "data": data[req.username]}

    return {"error": "Invalid action"}

@app.post("/generate-data-from-csv")
async def generate_data_from_csv(file: UploadFile = File(...), request: Request = None):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))

        synthetic_df = generate_general_purpose_data(df)

        output = io.StringIO()
        synthetic_df.to_csv(output, index=False)
        output.seek(0)

        return StreamingResponse(
            output,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=synthetic_data.csv"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

API_KEY_FILE = "api_keys.json"

class UserRequest(BaseModel):
    username: str


@app.post("/generate-key")
async def generate_key(data: UserRequest):
    try:
        new_api_key = f"sk-{uuid.uuid4().hex}"

        if os.path.exists(API_KEY_FILE):
            with open(API_KEY_FILE, "r") as f:
                keys = json.load(f)
        else:
            keys = {}

        if data.username not in keys:
            keys[data.username] = []

        keys[data.username].append(new_api_key)

        with open(API_KEY_FILE, "w") as f:
            json.dump(keys, f, indent=2)

        return {"apiKey": new_api_key}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating API key: {str(e)}")


@app.post("/get-all-keys")
async def get_all_keys(data: UserRequest):
    try:
        if not os.path.exists(API_KEY_FILE):
            return {"keys": []}  # No keys yet
        
        with open(API_KEY_FILE, "r") as f:
            keys = json.load(f)

        # Return only keys for that username
        user_keys = keys.get(data.username, [])

        return {"keys": user_keys}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving API keys: {str(e)}")

class GenerateDataRequest(BaseModel):
    session_key: str
    data: dict

@app.post("/generate_general_purpose_data")
async def generate_data(request: GenerateDataRequest):
    try:
        original_df = pd.DataFrame(request.data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid input data format: {e}")

    try:
        synthetic_df = generate_general_purpose_data(original_df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data generation failed: {e}")

    return {"synthetic_data": synthetic_df.to_dict(orient="records")}
