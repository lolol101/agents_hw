from enum import Enum
from pydantic import BaseModel, Field
from langgraph.graph import MessagesState

class RequestType(Enum):
    QUESTION = "question"
    TASK = "task"
    SMALL_TALK = "small_talk"
    COMPLAINT = "complaint"
    UNKNOWN = "unknown"

class Classification(BaseModel):
    request_type: RequestType = Field(description="request type")
    confidence: float = Field(ge=0, le=1, description="classificator's response confidence")
    reasoning: str = Field(description="short explanation of response")

class AssistantResponse(BaseModel):
    content: str = Field(description="response's text")
    request_type: RequestType = Field(description="request type")
    confidence: float = Field(ge=0, le=1, description="classificator's response confidence")
    tokens_used: int = Field(description="approximate number of tokens used")
    
class GeneralModelResponse(BaseModel):
    content: str = Field(description="response's text")
    confidence: float = Field(ge=0, le=1, description="classificator's response confidence, number between 0 and 1")

class State(MessagesState):
    assistant_response: AssistantResponse
    request_type: str
    conversation_character: str
    memory_strategy: str
    streaming: bool
    