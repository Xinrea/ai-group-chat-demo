"""LangGraph single-node graph template.

Returns a predefined response. Replace logic and configuration as needed.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
import os
from typing import Annotated, Any, Dict, List, Optional

from langgraph.graph import StateGraph
from langgraph.graph.state import RunnableConfig, logger
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_openai import ChatOpenAI


class SelectorOutput(BaseModel):
    next_team_member: str = Field(
        description="The name of the next team member to speak."
    )
    reason: str = Field(description="The reason for the selection.")


selector_model = ChatOpenAI(
    model="google/gemini-2.5-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
).with_structured_output(SelectorOutput)

agent_model = ChatOpenAI(
    model="google/gemini-2.5-pro",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


@dataclass
class State:
    messages: Annotated[List[AnyMessage], operator.add]
    next_team_member: Optional[str] = None


class Agent(TypedDict):
    """Agent."""

    name: str
    description: str


agents: List[Agent] = [
    Agent(
        name="Writer",
        description="A writer agent that writes a story about the user's input.",
    ),
    Agent(
        name="Researcher",
        description="A researcher agent that researches the user's input.",
    ),
    Agent(name="Planner", description="A planner agent that plans the user's input."),
    Agent(
        name="Grammar Checker",
        description="A grammar checker agent that checks the user's input for grammar errors.",
    ),
    Agent(
        name="Helper",
        description="A helpful assistant that helps the user with their input.",
    ),
]


async def selector_node(state: State, runtime: Runtime[Any]) -> Dict[str, Any]:
    """Process input and returns output.

    Can use runtime context to alter behavior.
    """

    prompt = f"""
    You are a selector that selects the next team member to speak based on conversation history and user's input.
    The conversation history is: {state.messages}
    The team members are: {agents}
    Return the name of the next team member to use and the reason for the selection.
    1. You should specially focus on the last message, if the last message is talking to user, return "__end__".
    2. If last message is sent by user, never return "__end__".
    3. If the last message is talking to an team member, return the name of the team member to speak.
    4. If the last message is not explicitly talking to an team member, and not talking to user, choose the team member that is most likely to speak in this context.
    5. If not necessary, don't return "__end__", which means user have to intervene.
    """
    result = await selector_model.ainvoke(prompt)
    return {"next_team_member": result.next_team_member}


async def router(state: State, runtime: Runtime[Any]) -> str:
    """Router agent that routes the user's input to the next team member."""
    if state.next_team_member is None:
        return "__end__"
    return state.next_team_member


async def model_node(state: State, config: RunnableConfig) -> Dict[str, Any]:
    """Model node that uses the model to help the user."""
    agent_name = state.next_team_member
    if agent_name is None:
        return {"messages": state.messages}
    agent = next(agent for agent in agents if agent["name"] == agent_name)
    prompt = f"""
    You are in a team that is working together to help the user with their input,
    The team members are: {[agent['name'] for agent in agents]}
    You are the {agent['name']} that {agent['description']}.
    You can mention the other team members in your response if you need other team members to help you.
    Or you can ask the user for help if you need help.
    In the conversation history, team members' message content is in the format of @[role]: [content].
    You can assume that the user knows the abilities of the team members, you don't need to introduce yourself if don't have to.
    You should not only talk to user, you can also talk to other team members.
    You MUST NOT response as other team members, you must response as yourself.
    You MUST end your response if you want other team members to respond.
    You MUST NOT have multiple @[role] in your response, you can only mention one team member in your response.
    You MUST mention user as @[user] in your response if you are talking to user.
    You MUST mention user when you have low confidence about making a decision or lack of information.
    You MUST NOT repeat content of previous messages in your response, if you want to make corrections, you should only mention the corrections, not the whole message.
    """
    system_message = SystemMessage(content=prompt)
    messages = [system_message, *state.messages]
    result = await agent_model.ainvoke(messages, config=config)
    if result.content is not None:
        result.content = f"@[{agent_name}]:\n\n{result.content}"
    return {"messages": [result]}


async def should_continue(state: State, config: RunnableConfig) -> bool:
    if state.messages[-1].type == "tool":
        return "tool_node"
    return "selector_node"


async def tool_node(state: State, config: RunnableConfig) -> Dict[str, Any]:
    """Tool node that uses the tool to help the user."""
    # todo
    return "model_node"


# Define the graph
graph = (
    StateGraph(State)
    .add_node(model_node)
    .add_node(selector_node)
    .add_node(tool_node)
    .add_edge("__start__", "selector_node")
    .add_conditional_edges(
        "selector_node",
        router,
        {
            "Writer": "model_node",
            "Researcher": "model_node",
            "Planner": "model_node",
            "Grammar Checker": "model_node",
            "Helper": "model_node",
            "__end__": "__end__",
        },
    )
    .add_conditional_edges(
        "model_node",
        should_continue,
        {
            "tool_node": "tool_node",
            "selector_node": "selector_node",
        },
    )
    .add_edge("tool_node", "model_node")
    .compile(name="agent")
)
