import argparse

from smart_assistant import SmartAssistantCLI

DEFAULT_CONVERSATION_CHARACTER = "friendly"
DEFAULT_MEMORY_STRATEGY = "buffer"
CONVERSATION_CHARACTERS = ["friendly", "professional", "sarcastic", "pirate"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Smart Assistant CLI')
    parser.add_argument('--streaming', '-s', action='store_true', help='Enable streaming mode')
    parser.add_argument('--no-streaming', action='store_false', dest='streaming', help='Disable streaming mode')
    
    parser.add_argument('--character', '-c', 
        choices=CONVERSATION_CHARACTERS, 
        default=DEFAULT_CONVERSATION_CHARACTER,
        help='Conversation character'
    )
    parser.add_argument('--memory', '-m', 
        choices=['buffer', 'summary'],
        default=DEFAULT_MEMORY_STRATEGY,
        help='Memory strategy'
    
    )
    parser.add_argument('--model', type=str, help='Name of model to use')
    
    args = parser.parse_args()
    
    streaming_mode = args.streaming if hasattr(args, 'streaming') else False

    assistant = SmartAssistantCLI(
        conversation_character=args.character,
        memory_strategy=args.memory,
        model_name=args.model
    )

    assistant.setup()
    assistant.run(streaming_mode)