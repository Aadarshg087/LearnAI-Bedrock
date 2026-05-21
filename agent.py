"""
Production-Ready LangGraph Agent for AWS Deployment
A customer support agent that can search knowledge base, check order status, and escalate issues
"""

import os
from typing import TypedDict, Annotated, Sequence
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
import operator

# Environment variables (set in AWS Lambda/ECS)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# ============================================================================
# DEFINE TOOLS (These would connect to real AWS services in production)
# ============================================================================

@tool
def search_knowledge_base(query: str) -> str:
    """Search the company knowledge base for information.
    In production, this would query AWS OpenSearch or DynamoDB."""
    
    # Mock response - replace with actual AWS OpenSearch query
    knowledge = {
        "return policy": "30-day return policy for all items. Contact support@company.com",
        "shipping": "Free shipping on orders over $50. 3-5 business days delivery",
        "warranty": "1-year warranty on all electronics. Extended warranties available"
    }
    
    for key, value in knowledge.items():
        if key in query.lower():
            return f"Found: {value}"
    
    return "No relevant information found in knowledge base."

@tool
def check_order_status(order_id: str) -> str:
    """Check the status of an order by order ID.
    In production, this would query DynamoDB or RDS."""
    
    # Mock response - replace with actual database query
    if not order_id.startswith("ORD"):
        return "Invalid order ID format. Must start with 'ORD'"
    
    # Simulate AWS DynamoDB query
    mock_orders = {
        "ORD123": "Shipped - Expected delivery Jan 5, 2026",
        "ORD456": "Processing - Will ship within 24 hours",
        "ORD789": "Delivered on Dec 28, 2025"
    }
    
    status = mock_orders.get(order_id, "Order not found")
    return f"Order {order_id}: {status}"

@tool
def escalate_to_human(issue: str) -> str:
    """Escalate complex issues to human support.
    In production, this would create a ticket in your support system."""
    
    # Mock response - replace with actual SNS notification or SQS message
    ticket_id = f"TKT{hash(issue) % 10000}"
    
    # In production: send to AWS SNS or SQS
    # sns_client.publish(TopicArn=SUPPORT_TOPIC_ARN, Message=issue)
    
    return f"Issue escalated. Ticket {ticket_id} created. A human agent will respond within 1 hour."

# ============================================================================
# DEFINE AGENT STATE
# ============================================================================

class AgentState(TypedDict):
    """State that the agent maintains throughout the conversation."""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next_action: str

# ============================================================================
# DEFINE AGENT NODES
# ============================================================================

def should_continue(state: AgentState) -> str:
    """Determine if the agent should continue or end."""
    messages = state["messages"]
    last_message = messages[-1]
    
    # If there are no tool calls, we're done
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return "end"
    
    return "continue"

def call_model(state: AgentState):
    """Call the LLM to decide next action."""
    
    # Initialize Claude
    model = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        api_key=ANTHROPIC_API_KEY,
        temperature=0
    )
    
    # Bind tools to the model
    tools = [search_knowledge_base, check_order_status, escalate_to_human]
    model_with_tools = model.bind_tools(tools)
    
    # System prompt
    system_message = """You are a helpful customer support agent. You have access to:
1. A knowledge base with company policies
2. Order status checker
3. Ability to escalate to human support

Be concise and helpful. Use tools when needed to provide accurate information.
If you can't help or the issue is complex, escalate to human support."""
    
    messages = [HumanMessage(content=system_message)] + state["messages"]
    response = model_with_tools.invoke(messages)
    
    return {"messages": [response]}

# ============================================================================
# BUILD THE AGENT GRAPH
# ============================================================================

def create_agent():
    """Create the LangGraph agent."""
    
    # Initialize graph with state
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode([search_knowledge_base, check_order_status, escalate_to_human]))
    
    # Set entry point
    workflow.set_entry_point("agent")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "continue": "tools",
            "end": END
        }
    )
    
    # Add edge from tools back to agent
    workflow.add_edge("tools", "agent")
    
    # Compile with memory (for conversation history)
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app

# ============================================================================
# AWS LAMBDA HANDLER
# ============================================================================

# Global variable to reuse agent across invocations (Lambda warm starts)
agent = None

def lambda_handler(event, context):
    """
    AWS Lambda handler function.
    
    Expected event structure:
    {
        "user_message": "What's your return policy?",
        "session_id": "user123",
        "conversation_history": []  # Optional
    }
    """
    
    global agent
    
    # Initialize agent on cold start
    if agent is None:
        agent = create_agent()
    
    try:
        # Extract inputs
        user_message = event.get("user_message", "")
        session_id = event.get("session_id", "default")
        
        if not user_message:
            return {
                "statusCode": 400,
                "body": {"error": "user_message is required"}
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
        
        # Return success response
        return {
            "statusCode": 200,
            "body": {
                "response": response_text,
                "session_id": session_id,
                "message_count": len(result["messages"])
            }
        }
        
    except Exception as e:
        # Log error (would go to CloudWatch)
        print(f"Error processing request: {str(e)}")
        
        return {
            "statusCode": 500,
            "body": {"error": f"Internal error: {str(e)}"}
        }

# ============================================================================
# LOCAL TESTING
# ============================================================================

def test_locally():
    """Test the agent locally before deploying to AWS."""
    
    print("Testing agent locally...\n")
    
    agent = create_agent()
    config = {"configurable": {"thread_id": "test_session"}}
    
    test_messages = [
        "What's your return policy?",
        "Can you check order ORD123?",
        "I have a complex billing issue that needs immediate attention"
    ]
    
    for msg in test_messages:
        print(f"\n{'='*60}")
        print(f"User: {msg}")
        print(f"{'='*60}")
        
        result = agent.invoke(
            {"messages": [HumanMessage(content=msg)]},
            config
        )
        
        last_message = result["messages"][-1]
        print(f"Agent: {last_message.content}")

if __name__ == "__main__":
    # For local testing
    test_locally()