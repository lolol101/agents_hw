from typing import Literal
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

from memory_manager import MessagesMemoryManager
from models_and_states import Classification, GeneralModelResponse

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError
from prompts import classifier_prompt, assistant_prompt, history_summurization_prompt, request_type_prompt_instructions

from models_and_states import AssistantResponse

ERROR_LIMIT = 5

DEFAULT_CONVERSATION_CHARACTER = "friendly"
DEFAULT_MEMORY_STRATEGY = "buffer"

REQUEST_TYPES = ["question", "task", "small_talk", "complaint", "unknown"]
CONVERSATION_CHARACTERS = ["friendly", "professional", "sarcastic", "pirate"]

class SmartAssistantCLI:
    def __init__(
            self, 
            conversation_character: str = DEFAULT_CONVERSATION_CHARACTER,
            memory_strategy: str = DEFAULT_MEMORY_STRATEGY,
            model_name: Literal["qwen2.5:7b-instruct", "qwen2.5:14b-instruct", "llama3.1:8b"] = "qwen2.5:7b-instruct"
        ):
        self.conversation_character = conversation_character
        self.memory_strategy = memory_strategy
        self.model_name = model_name
        
        self.general_llm = None
        self.determenistic_llm = None
        self.classifier_llm_chain = None
        self.assistant_llm_chains = {}
        self.memory_manager = None
        self.setup_complete = False
        self.last_response = None
        
    def setup(self):
        """
        The `setup` initializes the fallback, classifier and  general llms, also llm_chains and memory manager. \
            
        Need to be called before `run` method
        """
        self.fallback_llm = ChatOpenAI(
            model="llama3.1:8b",
            api_key="",
            base_url="http://localhost:11434/v1",
            temperature=0.7,
            max_tokens=1024,
            top_p=0.8
        )
        
        self.general_llm = ChatOpenAI(
            model=self.model_name,
            api_key="",
            base_url="http://localhost:11434/v1",
            temperature=0.7,
            max_tokens=1024,
            top_p=0.8
        ).with_fallbacks([self.fallback_llm])
        
        self.determenistic_llm = ChatOpenAI(
            model="qwen2.5:7b-instruct",
            api_key="",
            base_url="http://localhost:11434/v1",
            max_tokens=1024,
        )
        
        # classifier
        self.classifier_llm_chain = (
            classifier_prompt 
            | self.determenistic_llm
                .with_structured_output(Classification)
                .with_retry(
                    retry_if_exception_type=(OutputParserException, ValidationError), 
                    stop_after_attempt=ERROR_LIMIT
                )
        )
        
        # Assistants for each request type
        self.assistant_llm_chains = {}
        self.stream_assistant_llm_chains = {}
        for request_type in REQUEST_TYPES:
            self.assistant_llm_chains[request_type] = (
                assistant_prompt.partial(
                    request_type_instruction=request_type_prompt_instructions[request_type]
                )
                | self.general_llm
                    .with_structured_output(GeneralModelResponse)
                    .with_retry(
                        retry_if_exception_type=(OutputParserException, ValidationError), 
                        stop_after_attempt=ERROR_LIMIT
                    )
            )
            self.stream_assistant_llm_chains[request_type] = (
                assistant_prompt.partial(
                    request_type_instruction=request_type_prompt_instructions[request_type]
                )
                | self.general_llm
            )
        
        self.memory_manager = MessagesMemoryManager(
            history_summurization_prompt | self.general_llm
        )
        self.setup_complete = True
    
    def process(self, user_input: str, streaming: bool) -> AssistantResponse:
        """
        The function `process` processes user input, classifies the request type, generates a response,
        and returns an `AssistantResponse`.
        
        :param user_input: User's input in the form of a string that needs to be processed by the
        assistant
        :type user_input: str
        :param streaming: The `streaming` parameter in the `process` function is a boolean flag that
        indicates whether the response should be streamed back in chunks or returned as a whole.
        :type streaming: bool
        :return: The `process` method returns an `AssistantResponse` object, which contains the
        generated response content, request type, confidence level, and the number of tokens used in the response.
        """
        if not self.setup_complete:
            raise RuntimeError("Setup must be called before processing")
        
        # request type classification
        classification = self.classifier_llm_chain.invoke({"input": user_input})
        
        response_text = ""
        request_type = classification.request_type.value
            
        print(f"[{request_type}] ", end="")
        
        inputs = {
            "conversation_character": self.conversation_character,
            "history": self.memory_manager.get_history(self.memory_strategy),
            "input": user_input
        }
        
        if streaming:
            for chunk in self.stream_assistant_llm_chains[request_type].stream(inputs):
                if hasattr(chunk, 'content'):
                    response_text += chunk.content
                    print(chunk.content, end="", flush=True)
                else:
                    response_text += str(chunk)
                    print(str(chunk), end="", flush=True)
            print()
            
            tokens_used = int(len(response_text.split()) * 1.3)
            confidence = 0.0
            
        else:
            response = self.assistant_llm_chains[request_type].invoke(inputs)
            
            response_text = response.content
            confidence = response.confidence if hasattr(response, 'confidence') else 0.0
            tokens_used = int(len(response_text.split()) * 1.3)
            
            print(response_text)
            
        # printing statistics
        print(f"confidence: {confidence} | tokens: ~{tokens_used}\n")
            
        assistant_response = AssistantResponse(
            content=response_text,
            request_type=request_type,
            confidence=confidence,
            tokens_used=tokens_used,
        )
        
        self.last_response = assistant_response
        
        return assistant_response
                    
    def run(self, streaming=False):
        """
        The `run` function that works after successful `setup`, interacts with the
        user, handles commands, processes input, and updates memory.
        
        :param streaming: The `streaming` parameter in the `run` method is a boolean parameter that
        determines whether the assistant should process input in real-time streaming mode.
        """
        if not self.setup_complete:
            print("Setup is not complete! Please call setup() first.")
            return
        
        print("====================================================")
        print(f"Current settings: Character={self.conversation_character}, "
              f"Memory={self.memory_strategy}, Model={self.model_name}\n")
        print("Smart assistant. Type /help to see allowed commands.")
        print("====================================================")

        
        while True:
            user_input = input("> ").strip()
            
            if user_input.startswith("/"):
                self.handle_command(user_input)
                continue
            
            if not user_input:
                continue
            
            print("Assistant: ", end="")
            assistant_response = self.process(user_input, streaming)
            
            # Updating memory
            self.memory_manager.add_messages([
                HumanMessage(content=user_input),
                AIMessage(content=assistant_response.content)
            ])
            
    def handle_command(self, command: str):
        """
        This function handles various commands for managing conversation settings and history.
        
        :param cmd: The `command` parameter represents the command string that is passed to this
        method for execution. The method then checks the command against predefined commands such as \
        /clear, /character, /memory, /status, /help and /quit.
        :type cmd: str
        """
        parts = command.strip().split()
        
        if not parts:
            return
        
        command = parts[0].lower()

        if command == "/clear":
            if self.memory_manager:
                self.memory_manager.messages.clear()
            print("Conversation history cleared.\n")

        elif command == "/character" and len(parts) > 1:
            new_character = parts[1]
            if new_character in CONVERSATION_CHARACTERS:
                self.conversation_character = new_character
                print(f"Character changed to: {new_character}\n")
            else:
                print(f"Available characters: {', '.join(CONVERSATION_CHARACTERS)}\n")

        elif command == "/memory" and len(parts) > 1:
            new_strategy = parts[1]
            if new_strategy in ["buffer", "summary"]:
                self.memory_strategy = new_strategy
                print(f"Memory strategy changed to: {new_strategy}\n")
            else:
                print("Available strategies: buffer, summary\n")

        elif command == "/status":
            print("Status:")
            print(f"   Character: {self.conversation_character}")
            print(f"   Memory strategy: {self.memory_strategy}")
            print(f"   Model: {self.model_name}")
            if self.memory_manager:
                print(f"   Messages in history: {len(self.memory_manager.messages)}")
            if self.last_response:
                print(f"   Last response tokens: {self.last_response.tokens_used}")
                print(f"   Last response confidence: {self.last_response.confidence}")
            print()

        elif command == "/help":
            print("Available commands:")
            print("  /clear                — clear conversation history")
            print("  /character <name>     — change character (friendly, professional, sarcastic, pirate)")
            print("  /memory <strategy>    — change memory strategy (buffer, summary)")
            print("  /status               — show current settings")
            print("  /help                 — show this help")
            print("  /quit                 — exit\n")

        elif command == "/quit":
            print("Goodbye!")
            exit(0)

        else:
            print("Unknown command. Type /help for help.\n")