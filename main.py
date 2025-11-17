import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq

#loading the .env file so the API key and model name are available as environment variables
#(I had to use override=True because sometimes VSCode keeps old values cached)
load_dotenv(override=True)

#getting my Groq API key from the .env file
#important: this must match the variable name exactly
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

#default model is llama 3.1 instant if nothing else is set
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

#just printing it out to confirm it loaded (it will show "None" if something is wrong)
print("Loaded Groq key:", GROQ_API_KEY)

#basic check in case the key isn't found
if not GROQ_API_KEY:
    # raising an exception here because the app can't run without a valid key
    raise RuntimeError("GROQ_API_KEY is not set. Check your .env file.")

#creating the Groq client using the API key
client = Groq(api_key=GROQ_API_KEY)

#FastAPI app config
app = FastAPI(
    title="LLM FastAPI Demo (Groq)",
    description="Testing a simple chat endpoint using Groq's LLMs.",
    version="0.2.0",
)

#data model for the incoming request
class ChatRequest(BaseModel):
    message: str  #user message

#data model for the outgoing response
class ChatResponse(BaseModel):
    reply: str  #model's reply


@app.get("/")
def read_root():
    #basic health check so I know the API is actually running
    return {"message": "LLM FastAPI demo (Groq) is running"}


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    """
    This endpoint takes the user's message and sends it to the Groq model.
    The model replies back, and we return that reply.
    """
    try:
        #sending the prompt to the LLM
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant for a demo."},
                {"role": "user", "content": body.message},
            ],
            max_tokens=300,
        )

        #extracting the text of the model's reply
        reply_text = completion.choices[0].message.content

        #wrapping it in the response model
        return ChatResponse(reply=reply_text)

    except Exception as e:
        #simple error handling (still learning how to do detailed error logs)
        raise HTTPException(status_code=500, detail=str(e))
