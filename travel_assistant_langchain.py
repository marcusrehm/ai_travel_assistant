import os
import google.generativeai as genai
from mem0 import Memory
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional, Union

# LangChain imports
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, PrivateAttr, ConfigDict
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from langchain_core.language_models import BaseLLM
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.outputs import LLMResult, Generation

# Load environment variables from .env file
load_dotenv()

GEMINI_MODEL = "gemini-2.5-flash-lite"

# Configuration optimized to reduce mem0 JSON parsing issues
config = {
    "embedder": {
        "provider": "gemini",
        "config": {
            "model": "models/text-embedding-004",
        }
    },
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "travel_memories",
            "path": "./chroma_db"
        }
    },
    "llm": {
        "provider": "gemini",
        "config": {
            "model": GEMINI_MODEL,
            "temperature": 0,
        },
    },
    "version": "v1.1",
}

# Pydantic Models for Memory Tools (adapted for open source mem0)

class Message(BaseModel):
    role: str = Field(description="Role of the message sender (user or assistant)")
    content: str = Field(description="Content of the message")

class AddMemoryInput(BaseModel):
    data: Union[str, List[Message]] = Field(description="Data to add to memory - can be a string or list of messages")
    user_id: str = Field(description="ID of the user associated with this memory")
    metadata: Optional[Dict[str, Any]] = Field(description="Additional metadata for the memory", default=None)
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{
                "data": "I'm Alex, I'm a vegetarian and allergic to nuts. I love traveling to Europe.",
                "user_id": "alex",
                "metadata": {"food_preferences": "vegetarian", "allergies": "nuts"}
            }]
        }
    )

class SearchMemoryInput(BaseModel):
    query: str = Field(description="The search query string")
    user_id: str = Field(description="ID of the user to search memories for")
    limit: Optional[int] = Field(description="Maximum number of results to return", default=10)
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{
                "query": "what are my food preferences?",
                "user_id": "alex",
                "limit": 5
            }]
        }
    )

class GetAllMemoryInput(BaseModel):
    user_id: str = Field(description="ID of the user to get all memories for")
    limit: Optional[int] = Field(description="Maximum number of results to return", default=50)
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{
                "user_id": "alex",
                "limit": 20
            }]
        }
    )

class DeleteMemoryInput(BaseModel):
    memory_id: str = Field(description="ID of the memory to delete")
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{
                "memory_id": "mem_123456"
            }]
        }
    )

# Custom Gemini LLM wrapper for LangChain
class GeminiLLM(BaseLLM):
    """Custom LangChain LLM wrapper for Google Gemini"""
    
    # Use PrivateAttr for non-serializable attributes
    _client: Any = PrivateAttr()
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        self._client = genai.GenerativeModel(GEMINI_MODEL)
    
    @property
    def client(self):
        """Access to the Gemini client"""
        return self._client
    
    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate text from a list of prompts."""
        generations = []
        
        for prompt in prompts:
            try:
                response = self.client.generate_content(prompt)
                text = response.text if response.text else "No response generated"
                generations.append([Generation(text=text)])
            except Exception as e:
                error_text = f"Error generating response: {e}"
                generations.append([Generation(text=error_text)])
        
        return LLMResult(generations=generations)
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Call the Gemini API to generate text."""
        try:
            response = self.client.generate_content(prompt)
            return response.text if response.text else "No response generated"
        except Exception as e:
            return f"Error generating response: {e}"
    
    @property
    def _llm_type(self) -> str:
        return "gemini"

class Mem0LangChainTools:
    """LangChain Tools wrapper for mem0 open source version"""
    
    def __init__(self):
        try:
            self.memory = Memory.from_config(config)
            print("✅ Memory system initialized successfully")
        except Exception as e:
            print(f"⚠️  Warning: Memory system initialization failed - {e}")
            self.memory = None
    
    def add_memory(self, data: Union[str, List[Message]], user_id: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Add data to memory with associated user ID and metadata."""
        if self.memory is None:
            return {"error": "Memory system not initialized"}
            
        try:
            # Convert Message objects to dict if needed
            if isinstance(data, list):
                data = [msg.dict() if isinstance(msg, Message) else msg for msg in data]
            
            result = self.memory.add(data, user_id=user_id, metadata=metadata, infer=True)
            return {"success": True, "message": "Memory added successfully", "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def search_memory(self, query: str, user_id: str, limit: Optional[int] = 10) -> Dict[str, Any]:
        """Search memory with the given query for a specific user."""
        if self.memory is None:
            return {"error": "Memory system not initialized"}
            
        try:
            result = self.memory.search(query, user_id=user_id, limit=limit)
            memories = [m['memory'] for m in result.get('results', [])]
            return {"success": True, "memories": memories, "count": len(memories)}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def get_all_memory(self, user_id: str, limit: Optional[int] = 50) -> Dict[str, Any]:
        """Retrieve all memories for a specific user."""
        if self.memory is None:
            return {"error": "Memory system not initialized"}
            
        try:
            result = self.memory.get_all(user_id=user_id, limit=limit)
            memories = [m['memory'] for m in result.get('results', [])]
            return {"success": True, "memories": memories, "count": len(memories)}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def delete_memory(self, memory_id: str) -> Dict[str, Any]:
        """Delete a specific memory by ID."""
        if self.memory is None:
            return {"error": "Memory system not initialized"}
            
        try:
            self.memory.delete(memory_id)
            return {"success": True, "message": "Memory deleted successfully"}
        except Exception as e:
            return {"success": False, "error": str(e)}

class PersonalTravelAssistantLangChain:
    """Personal Travel Assistant using LangChain and mem0 tools"""
    
    def __init__(self):
        # Initialize memory tools
        self.mem0_tools = Mem0LangChainTools()
        
        # Initialize LLM
        self.llm = GeminiLLM()
        
        # Create LangChain tools
        self.tools = self._create_tools()
        
        # Create agent
        self.agent = self._create_agent()
    
    def _create_tools(self) -> List[StructuredTool]:
        """Create LangChain structured tools for mem0 operations."""
        
        add_tool = StructuredTool(
            name="add_memory",
            description="Add new information to memory for a user. Use this to store travel preferences, past conversations, or any information that should be remembered.",
            func=self.mem0_tools.add_memory,
            args_schema=AddMemoryInput
        )
        
        search_tool = StructuredTool(
            name="search_memory",
            description="Search through stored memories for a user. Use this to find relevant past information, preferences, or experiences.",
            func=self.mem0_tools.search_memory,
            args_schema=SearchMemoryInput
        )
        
        get_all_tool = StructuredTool(
            name="get_all_memory",
            description="Retrieve all memories for a user. Use this to get a complete view of what is known about a user.",
            func=self.mem0_tools.get_all_memory,
            args_schema=GetAllMemoryInput
        )
        
        delete_tool = StructuredTool(
            name="delete_memory",
            description="Delete a specific memory by ID. Use this to remove outdated or incorrect information.",
            func=self.mem0_tools.delete_memory,
            args_schema=DeleteMemoryInput
        )
        
        return [add_tool, search_tool, get_all_tool, delete_tool]
    
    def _create_agent(self) -> AgentExecutor:
        """Create a ReAct agent with mem0 tools."""
        
        prompt_template = """You are a personal travel AI assistant. Help users plan trips and provide travel recommendations based on their preferences and past interactions.

You have access to the following tools to manage memories:
- add_memory: Store new information about the user
- search_memory: Find relevant past information
- get_all_memory: Get all stored information about a user
- delete_memory: Remove specific information

Always search for relevant memories before providing recommendations. Store new preferences and information from conversations.

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Question: {input}
{agent_scratchpad}"""

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["input", "agent_scratchpad"],
            partial_variables={
                "tools": "\n".join([f"{tool.name}: {tool.description}" for tool in self.tools]),
                "tool_names": ", ".join([tool.name for tool in self.tools]),
            }
        )
        
        agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        return AgentExecutor(agent=agent, tools=self.tools, verbose=True, handle_parsing_errors=True)
    
    def ask_question(self, question: str, user_id: str) -> str:
        """Ask a question to the travel assistant."""
        try:
            # Add user_id context to the question
            enhanced_question = f"User ID: {user_id}\n\nQuestion: {question}"
            
            # Run the agent - invoke expects a dictionary with input keys
            result = self.agent.invoke({"input": enhanced_question})
            
            # Extract the output from the result dictionary
            return result.get("output", str(result))
        except Exception as e:
            print(f"Error processing question: {e}")
            return "I'm sorry, I encountered an error while processing your question. Please try again."

# Usage example
def main():
    user_id = "traveler_123"
    ai_assistant = PersonalTravelAssistantLangChain()
    
    print("🌍 Personal Travel Assistant (LangChain + mem0)")
    print("Ask me about travel recommendations, and I'll remember your preferences!")
    print("Type 'q' or 'exit' to quit.\n")
    
    while True:
        question = input("Question: ")
        if question.lower() in ['q', 'exit']:
            print("✈️  Happy travels! Goodbye!")
            break
        
        print("\n" + "="*50)
        answer = ai_assistant.ask_question(question, user_id=user_id)
        print("="*50 + "\n")
        
        print(f"Answer: {answer}\n")
        print("-" * 50)

if __name__ == "__main__":
    main()
