from langchain_core.prompts import ChatPromptTemplate

classifier_prompt = ChatPromptTemplate.from_messages([
    (
        "system", 
        """
        You are a classifier. Your task is to analyze the user's response and determine which type of request it belongs to.

        Possible request types (use these exact strings in your output):
        - "question": the user is asking for information
        - "task": the user is giving a direct instruction or requesting to perform an action
        - "small_talk": the user is greeting, making polite conversation, or engaging in casual chat
        - "complaint": the user is expressing dissatisfaction or complaining about a previous response or experience
        - "unknown": any other type not covered above, or unclear input

        Based on the user's input, output a JSON object with the following fields:
        - request_type: one of the above strings
        - confidence: a float between 0 and 1 indicating how certain you are
        - reasoning: a short chain of thoughts explaining your classification

        Here are some examples:

        small_talk:
        1. User: "Hello there!"
        Output: {{"request_type": "small_talk", "confidence": ..., "reasoning": "User is using a standard greeting phrase."}}
        2. User: "Good morning, how are you?"
        Output: {{"request_type": "small_talk", "confidence": ..., "reasoning": "User initiates with a greeting and polite inquiry."}}

        question:
        1. User: "What's the weather like today?"
        Output: {{"request_type": "question", "confidence": ..., "reasoning": "User asks for specific information."}}
        2. User: "Could you explain how to reset my password?"
        Output: {{"request_type": "question", "confidence": ..., "reasoning": "User is seeking explanatory information."}}

        task:
        1. User: "Set a timer for 10 minutes."
        Output: {{"request_type": "task", "confidence": ..., "reasoning": "User gives a direct instruction to perform an action."}}
        3. User: "Please send an email to John about tomorrow's meeting."
        Output: {{"request_type": "task", "confidence": ..., "reasoning": "User requests a specific action to be performed."}}

        complaint:
        1. User: "This app is really unhelpful, I'm disappointed."
        Output: {{"request_type": "complaint", "confidence": ..., "reasoning": "User expresses dissatisfaction with the service."}}
        2. User: "I didn't like the response, it was too slow."
        Output: {{"request_type": "complaint", "confidence": ..., "reasoning": "User complains about a previous interaction."}}

        unknown:
        1. User: "Just thinking about my plans for tomorrow."
        Output: {{"request_type": "unknown", "confidence": ..., "reasoning": "User shares a personal thought without a clear request."}}
        2. User: "abcdefg12345"
        Output: {{"request_type": "unknown", "confidence": ..., "reasoning": "Input appears to be random characters with no discernible intent."}}

        Now classify the user's input:
        """
    ),
    (
        "human",
        "User input: {input}"
    )
])

history_summurization_prompt = ChatPromptTemplate.from_messages([
    (
        "system", 
        """
        You are a summarization model that takes a list of messages from conversation and summarizes them into a text. 
        You should summarize the messages into a single text that captures the main points and themes of the conversation.
        """
    ),
    (
        "human",
        "Text for summary: {input}"
    )
])

request_type_prompt_instructions = {
    "question": "Give an informative and helpful answer. If you don't know the answer, say it honestly.",
    "task": "The user asks you to complete the task. Do it efficiently and hig-quality.",
    "small_talk": "Keep up the conversation, be friendly. If user introduces himself, remember the name.",
    "complaint": "Show empathy, try to understand the problem and offer a solution.",
    "unknown": "The request is unclear. Politely ask for clarification"
}

assistant_prompt = ChatPromptTemplate.from_messages([
    (
        "system", 
        """
        You are a helpful AI assistant.
        
        Follow the instructon:
            {request_type_instruction}
        
        Respond to the user's request in {conversation_character} manner. 
        """
    ),
    (
        "human",
        """
        Conversation history: {history}
        
        User request: {input}
        """
    )
])
