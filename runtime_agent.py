"""
LangGraph Agent for AWS AgentCore Runtime Deployment
This agent uses AgentCore Gateway to access Lambda functions and APIs as MCP tools
"""

import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence
from langchain_openai import OpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import operator

# ============================================================================
# AGENTCORE CONFIGURATION
# ============================================================================

load_dotenv()

# These environment variables are automatically provided by AgentCore Runtime
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# AgentCore Gateway MCP endpoint URL (you'll set this after creating the gateway)
GATEWAY_MCP_URL = os.getenv("GATEWAY_MCP_URL", "")

# ============================================================================
# AGENT STATE
# ============================================================================

class AgentState(TypedDict):
    """State that the agent maintains throughout the conversation."""
    messages: Annotated[Sequence[BaseMessage], operator.add]

# ============================================================================
# AGENTCORE GATEWAY TOOLS
# ============================================================================

# Instead of defining tools directly, we'll use MCP client to connect to AgentCore Gateway
# which exposes Lambda functions and APIs as tools

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Note: In production, yofu'd use the MCP HTTP client to connect to AgentCore Gateway
# For this example, we'll show the pattern

async def get_gateway_tools():
    """
    Connect to AgentCore Gateway and retrieve available tools.
    Gateway automatically converts your Lambda functions and APIs into MCP tools.
    """
    # In production, use the HTTP MCP client to connect to your Gateway endpoint
    # The Gateway endpoint is automatically created when you set up AgentCore Gateway
    
    # Example: Connect to AgentCore Gateway via MCP
    # from mcp.client.streamable_http import streamablehttp_client
    # 
    # async with streamablehttp_client(
    #     url=GATEWAY_MCP_URL,
    #     auth=your_auth_provider  # OAuth or IAM
    # ) as (read_stream, write_stream, _):
    #     async with ClientSession(read_stream, write_stream) as session:
    #         await session.initialize()
    #         tools = await session.list_tools()
    #         return tools
    
    # For now, we'll simulate the tools that would be available through Gateway
    return []

# ============================================================================
# AGENT NODES
# ============================================================================

def should_continue(state: AgentState) -> str:
    """Determine if the agent should continue or end."""
    messages = state["messages"]
    last_message = messages[-1]
    
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return "end"
    
    return "continue"

def call_model(state: AgentState):
    """Call Claude with tools from AgentCore Gateway."""
    
    # Initialize Claude
    model = OpenAI(
        model="gpt-5",
        api_key=OPENAI_API_KEY,
        temperature=0.3
    )
    
    # In production, bind tools from AgentCore Gateway
    # tools = await get_gateway_tools()
    # model_with_tools = model.bind_tools(tools)
    
    # For now, use the model without tools
    model_with_tools = model
    
    # System prompt
    system_message = HumanMessage(content="""You are a helpful customer support agent. 
You have access to tools through AgentCore Gateway including:
- Database queries for order information
- Lambda functions for business logic
- External APIs for additional services

Use these tools when needed to provide accurate information.""")
    
    messages = [system_message] + state["messages"]
    response = model_with_tools.invoke(messages)
    
    return {"messages": [response]}

# ============================================================================
# BUILD THE AGENT
# ============================================================================

def create_agent():
    """Create the LangGraph agent for AgentCore Runtime."""
    
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("agent", call_model)
    
    # Set entry point
    workflow.set_entry_point("agent")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "continue": "agent",  # Loop back for tool calls
            "end": END
        }
    )
    
    # Compile with memory
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app

# ============================================================================
# AGENTCORE RUNTIME HANDLER
# ============================================================================

# AgentCore Runtime expects a specific handler function
agent = None

def agentcore_handler(event: dict, context: dict) -> dict:
    """
    AgentCore Runtime handler function.
    
    Expected event structure from AgentCore:
    {
        "prompt": "What's your return policy?",
        "runtimeSessionId": "session-123"
    }
    """
    
    global agent
    
    # Initialize agent on cold start
    if agent is None:
        agent = create_agent()
    
    try:
        # Extract inputs from AgentCore event
        user_message = event.get("prompt", "")
        session_id = event.get("runtimeSessionId", "default")
        
        if not user_message:
            return {
                "error": "prompt is required"
            }
        
        # Configure thread for conversation memory
        config = {"configurable": {"thread_id": session_id}}
        
        # Prepare input
        input_state = {
            "messages": [HumanMessage(content=user_message)]
        }
        
        # Run agent
        result = agent.invoke(input_state, config)
        
        # Extract response
        last_message = result["messages"][-1]
        response_text = last_message.content if hasattr(last_message, "content") else str(last_message)
        
        # Return in AgentCore format
        return {
            "response": response_text,
            "sessionId": session_id
        }
        
    except Exception as e:
        print(f"Error processing request: {str(e)}")
        return {
            "error": f"Internal error: {str(e)}"
        }

# ============================================================================
# LOCAL TESTING (Before AgentCore deployment)
# ============================================================================

if __name__ == "__main__":
    """Test the agent locally before deploying to AgentCore."""
    
    print("Testing agent locally...\n")
    
    test_events = [
        {
            "prompt": "What's your return policy?",
            "runtimeSessionId": "test-123"
        },
        {
            "prompt": "Can you check order ORD123?",
            "runtimeSessionId": "test-123"
        }
    ]
    
    for event in test_events:
        print(f"\n{'='*60}")
        print(f"User: {event['prompt']}")
        print(f"{'='*60}")
        
        result = agentcore_handler(event, {})
        print(f"Agent: {result.get('response', result.get('error'))}")