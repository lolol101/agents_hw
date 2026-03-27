from typing import List
from langchain_core.messages import AnyMessage, HumanMessage

class MessagesMemoryManager:
    def __init__(self, summarization_llm_chain, messages: List = [], buffer_limit=20):
        self.buffer_limit = buffer_limit
        self.summarization_llm_chain = summarization_llm_chain
        self.messages = messages
            
    def _messages_to_text(self, messages: List[AnyMessage]):
        """
        The function `_messages_to_text` converts a list of messages into a formatted text string with
        prefixes based on the message type.
    
        :param messages: The `messages` parameter is a list of objects of type `AnyMessage`.
        :type messages: List[AnyMessage]
        :return: The `_messages_to_text` method takes a list of messages as input and returns a string
        where each message is formatted based on its type. If the message is a `HumanMessage`, it is
        formatted as "Human: {content}", otherwise, it is formatted as "Assistant: {content}". The
        messages are joined together with newline characters in between.
        """
        return "\n".join(
                f"Human: {msg.content}" if isinstance(msg, HumanMessage) 
                else f"Assistant: {msg.content}" 
                for msg in messages
            )
    
    def get_history(self, strategy: str):
        """
        The function `get_history` retrieves message history based on the specified strategy, either
        returning a buffer of messages or a summary of all messages.
        
        :param strategy: The `strategy` parameter in the `get_history` method is used to determine how
        the chat history should be retrieved or presented. The method has two main strategies:
        :type strategy: str
        :return: The function `get_history` returns either the text messages based on the "buffer"
        strategy or a summary of all messages based on the "summary" strategy. If neither of these
        strategies is specified, an empty string is returned.
        """
        
        if strategy == "buffer" and len(self.messages) > 0:
            return self._messages_to_text(self.messages[-self.buffer_limit:])
        
        elif strategy == "summary":
            summary = self.summarization_llm_chain.invoke({"input": self._messages_to_text(self.messages)})
            return summary.content
        
        return ""
    
    def add_messages(self, messages: List):
        self.messages.extend(messages)        