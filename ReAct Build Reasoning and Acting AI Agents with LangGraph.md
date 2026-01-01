# **ReAct: Build Reasoning and Acting AI Agents with LangGraph**


You're a software engineer on a mission: build an AI agent that doesn't just respond—it thinks. In this lab, you'll step into the role of an AI architect, designing a smart assistant that solves tough problems by reasoning through them and taking purposeful actions.

Using the ReAct (Reasoning + Acting) framework, you'll teach your agent to think step by step, consult tools like search engines or calculators, and adapt on the fly. It’s not just about answers—it’s about how the agent gets there.

By the end of the lab, your AI will face a mystery that can’t be solved with knowledge alone. It will need logic, resourcefulness, and the ability to act—just like you, the engineer who built it.

## What is ReAct?

**ReAct** stands for **Reasoning + Acting**. It's a framework that combines:

1. **Reasoning**: The agent thinks through problems step by step, maintaining an internal dialogue about what it needs to do.
2. **Acting**: The agent can use external tools (search engines, calculators, APIs) to gather information or perform actions.
3. **Observing**: The agent processes the results from its actions and incorporates them into its reasoning.

This creates a powerful loop: **Think → Act → Observe → Think → Act → ...**

### Why ReAct Matters

Traditional language models are limited by their training data cutoff and can't access real-time information. ReAct agents overcome this by:
- Accessing current information through web searches
- Performing calculations with specialized tools
- Breaking down complex problems into manageable steps
- Adapting their approach based on intermediate results


## __Table of Contents__

<ol>
    <li><a href="#Objectives">Objectives</a></li>
    <li>
        <a href="#Setup-&-Installation">Setup & Installation</a>
        <ol>
            <li><a href="#Installing-Required-Libraries">Installing Required Libraries</a></li>
            <li><a href="#Importing-Required-Libraries">Importing Required Libraries</a></li>
        </ol>
    </li>
    <li>
        <a href="#Understanding-Tools-in-ReAct">Understanding Tools in ReAct</a>
        <ol>
            <li><a href="#1.-Web-Search-Tool">1. Web Search Tool</a></li>
            <li><a href="#Theory-behind-Web-Search-Tools">Theory behind Web Search Tools</a></li>
            <li><a href="#Testing-the-Search-Tool">Testing the Search Tool</a></li>
            <li><a href="#2.-Clothing-Recommendation-Tool">2. Clothing Recommendation Tool</a></li>
            <li><a href="#Why-this-Tool-Matters">Why this Tool Matters</a></li>
            <li><a href="#Creating-the-tool-Registry">Creating the tool Registry</a></li>
        </ol>
    </li>
    <li>
        <a href="#Setting-up-the-Language-Model">Setting up the Language Model</a>
        <ol>
            <li><a href="#Initializing-the-AI-Model">Initializing the AI Model</a></li>
            <li><a href="#Creating-the-System-Prompt">Creating the System Prompt</a></li>
            <li><a href="#The-System-Prompt's-Role">The System Prompt's Role</a></li>
            <li><a href="#Binding-Tools-to-the-Model">Binding Tools to the Model</a></li>
            <li>
                <a href="#Understanding-Agent-State">Understanding Agent State</a>
                <ol>
                    <li><a href="#What-is-Agent-State?">What is Agent State?</a></li>
                    <li><a href="#Demonstrating-State-Management">Demonstrating State Management</a></li>
                </ol>
            </li>
            <li>
                <a href="#Manual-ReAct-Execution-(Understanding-the-Flow)">Manual ReAct Execution (Understanding the Flow)</a>
                <ol>
                    <li><a href="#Step-1:-Initial-Query-Processing">Step 1: Initial Query Processing</a></li>
                    <li><a href="#Step-2:-Tool-Execution">Step 2: Tool Execution</a></li>
                    <li><a href="#Step-3:-Processing-Results-and-Next-Action">Step 3: Processing Results and Next Action</a></li>
                    <li><a href="#Step-4:-Final-Response-Generation">Step 4: Final Response Generation</a></li>
                </ol>
            </li>
            <li>
                <a href="#Automating-ReAct-with-Graphs">Automating ReAct with Graphs</a>
                <ol>
                    <li><a href="#Why-Use-Graphs?">Why Use Graphs?</a></li>
                    <li><a href="#Building-the-Core-Functions">Building the Core Functions</a></li>
                    <li><a href="#Constructing-the-State-Graph">Constructing the State Graph</a></li>
                    <li><a href="#Visualizing-the-Graph">Visualizing the Graph</a></li>
                </ol>
            </li>
            <li>
                <a href="#Running-the-Complete-ReAct-Agent">Running the Complete ReAct Agent</a>
                <ol>
                    <li><a href="#Final-Execution">Final Execution</a></li>
                    <li><a href="#The-Complete-ReAct-Cycle">The Complete ReAct Cycle</a></li>
                </ol>
            </li>
        </ol>
    </li>
    <li>
        <a href="#Key-Takeaways">Key Takeaways</a>
        <ol>
            <li><a href="#What-Makes-ReAct-Powerful">What Makes ReAct Powerful</a></li>
            <li><a href="#Best-Practices">Best Practices</a></li>
        </ol>
    </li>
    <li>
        <a href="#Exercises">Exercises</a>
        <ol>
            <li><a href="#Exercise-1---Build-a-Calculator-Tool">Exercise 1 - Build a Calculator Tool</a></li>
            <li><a href="#Exercise-2---Create-a-News-Summary-Tool">Exercise 2 - Create a News Summary Tool</a></li>
        </ol>
    </li>
    <li><a href="#Testing-Your-Solutions">Testing Your Solutions</a></li>
    <li><a href="#Authors">Authors</a></li>
</ol>


## Objectives

After completing this lab you will be able to:

 - Use the ReAct framework to solve multi-step problems with external tools
 - Teach an AI agent to reason step by step, take actions, and adapt based on results
 - Build a smart assistant that can handle tasks requiring logic and tool use


## Setup & Installation


For this lab, we will be using the following libraries:


- [`LangGraph`](https://www.langchain.com/langgraph): A framework for building stateful, multi-step AI applications using graphs.
- [`LangChain`](https://www.langchain.com/): A toolkit that provides tools and abstractions for working with language models.
- [`LangChain-OpenAI`](https://python.langchain.com/docs/integrations/llms/openai/): OpenAI integration for LangChain.
- [`LangChain-Community`](https://python.langchain.com/api_reference/community/index.html): Community-contributed tools and integrations.


### Installing Required Libraries



```python
%%capture
!pip install -U langgraph langchain-openai
```


```python
%%capture
!pip install langgraph==0.3.34 langchain-openai==0.3.14 langchainhub==0.1.21 langchain==0.3.24 pygraphviz==1.14 langchain-community==0.3.23
```

### Understanding Tools in ReAct

Tools are the "acting" part of ReAct. They give the agent capabilities beyond just generating text. Let's build two essential tools:

#### 1. Web Search Tool
### Tavily Search API Key Setup

We'll use Tavily search as our external research tool. You can get an API key at https://app.tavily.com/sign-in   


**Disclaimer:** Signing up for Tavily provides you with free credits, more than enough for this project's needs. If you require additional credits for further use, please add them at your own discretion.

![image.png](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/UjJx1-0vss4_3lwsUF8n0w/image.png)

You need to copy the key from Tavily's API website and paste the key on the line ```os.environ["TAVILY_API_KEY"] = "YOUR_KEY_HERE"```



```python
import warnings 
warnings.filterwarnings('ignore')

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools import tool
import os
import json

os.environ["TAVILY_API_KEY"] = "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"

# Initialize the Tavily search tool
search = TavilySearchResults()

@tool
def search_tool(query: str):
    """
    Search the web for information using Tavily API.

    :param query: The search query string
    :return: Search results related to the query
    """
    return search.invoke(query)
```

### Theory behind Web Search Tools:
- Enable real-time information retrieval
- Overcome the knowledge cutoff limitation of language models
- Return structured data that the agent can process and reason about

### Testing the Search Tool



```python
search_tool.invoke("What's the weather like in Tokyo today?")

```




    [{'title': 'Tokyo weather in December 2025 - Weather25.com',
      'url': 'https://www.weather25.com/asia/japan/tokyo?page=month&month=December',
      'content': 'weather25.com\nSearch\nweather in Japan\nRemove from your favorite locations\nAdd to my locations\nShare\nweather in Japan\n\n# Tokyo weather in December 2025\n\nOvercast\nLight rain\nPatchy rain possible\nPatchy rain possible\nPartly cloudy\nPartly cloudy\nPatchy rain possible\nLight rain\nOvercast\nClear\nCloudy\nOvercast\nLight drizzle\nSunny\n\n## The average weather in Tokyo in December\n\nThe temperatures in Tokyo in December are quite cold with temperatures between 5°C and 12°C, warm clothes are a must. [...] You can expect about 3 to 8 days of rain in Tokyo during the month of December. It’s a good idea to bring along your umbrella so that you don’t get caught in poor weather.\n\nPlease note that Tokyo can expect a few days of snow in December.\n\nOur weather forecast can give you a great sense of what weather to expect in Tokyo in December 2025.\n\nIf you’re planning to visit Tokyo in the near future, we highly recommend that you review the 14 day weather forecast for Tokyo before you arrive. [...] | June | 25° / 19° | 8 | 22 | 0 | 258 mm | Good | Tokyo in June |\n| July | 29° / 24° | 8 | 23 | 0 | 192 mm | Ok | Tokyo in July |\n| August | 31° / 25° | 7 | 24 | 0 | 158 mm | Ok | Tokyo in August |\n| September | 27° / 21° | 8 | 22 | 0 | 248 mm | Good | Tokyo in September |\n| October | 22° / 15° | 7 | 24 | 0 | 286 mm | Ok | Tokyo in October |\n| November | 17° / 11° | 5 | 25 | 0 | 121 mm | Good | Tokyo in November |\n| December | 12° / 5° | 5 | 25 | 1 | 99 mm | Ok | Tokyo in December |',
      'score': 0.99957937},
     {'title': 'Weather for Tokyo, Japan - Time and Date',
      'url': 'https://www.timeanddate.com/weather/japan/tokyo',
      'content': '|  |  |  |  |  |  |  |  |\n ---  ---  ---  --- |\n| \\ Updated Monday, December 22, 2025 10:42:35 pm Tokyo time - Weather by CustomWeather, © 2025 | | | | | | | | [...] timeanddate.com\nFlag for Japan\n\n# Weather in Tokyo, Japan\n\nQuite cool.\n\nFeels Like: 34 °F  \nForecast: 52 / 38 °F  \nWind: 11 mph ↑ from North\n\n|  |  |\n --- |\n| Location: | Tokyo |\n| Current Time: | Dec 23, 2025 at 2:58:27 am |\n| Latest Report: | Dec 23, 2025 at 2:00 am |\n| Visibility: | N/A |\n| Pressure: | 30.44 "Hg |\n| Humidity: | 51% |\n| Dew Point: | 24 °F |\n\nLocation of Tokyo\nLocation\n\n## Upcoming 5 hours [...] | Sun | Mon | Tue | Wed | Thu | Fri | Sat |\n ---  ---  --- \n| 21 | 22  View historic weather | 23  52 / 38 °F | 24  47 / 41 °F | 25  58 / 45 °F | 26  50 / 34 °F | 27  46 / 33 °F |\n| 28  53 / 35 °F | 29  50 / 38 °F | 30  54 / 39 °F | 31  55 / 44 °F | 1  56 / 44 °F | 2  56 / 43 °F | 3  54 / 45 °F |\n| 4  51 / 42 °F | 5  51 / 42 °F | 6  50 / 38 °F | 7 | 8 | 9 | 10 |\n\nView historic weather\n\n52 / 38 °F\n\n47 / 41 °F\n\n58 / 45 °F\n\n50 / 34 °F\n\n46 / 33 °F\n\n53 / 35 °F\n\n50 / 38 °F\n\n54 / 39 °F\n\n55 / 44 °F',
      'score': 0.9950563},
     {'title': '10 Day Weather Minato-ku, Tokyo Prefecture, Japan',
      'url': 'https://weather.com/weather/tenday/l/Minato+ku+Tokyo+Prefecture+107+0052+Japan?canonicalCityId=89a9a327ec5fd290c4d12f51a20485cb',
      'content': 'Showers early, then partly cloudy for the afternoon. High 52F. Winds NNE at 10 to 15 mph. Chance of rain 50%.',
      'score': 0.950411},
     {'title': 'Tokyo, Tokyo, Japan Monthly Weather - AccuWeather',
      'url': 'https://www.accuweather.com/en/jp/tokyo/226396/december-weather/226396',
      'content': "# Tokyo, Tokyo\n\nTokyo\n\nTokyo\n\n## Around the Globe\n\nAround the Globe\n\n### Hurricane Tracker\n\n### Severe Weather\n\n### Radar & Maps\n\n### News & Features\n\n### Astronomy\n\n### Business\n\n### Climate\n\n### Health\n\n### Recreation\n\n### Sports\n\n### Travel\n\n### Warnings\n\n### Data Suite\n\n### Forensics\n\n### Advertising\n\n### Superior Accuracy™\n\n### Video\n\n## Monthly\n\n## December\n\n## 2025\n\n## Daily\n\n## Temperature Graph\n\n## Further Ahead\n\nFurther Ahead\n\n### January 2026\n\n### February 2026\n\n### March 2026 [...] Weather News\n\nIs it safe to eat snow? Here's what the science says\n\n4 days ago\n\n## Weather Near Tokyo:\n\n...\n\n...\n\n... [...] Weather Forecasts\n\nChristmas week US travelers to face stormy weather on West Coast\n\n22 hours ago\n\nFeatured Stories\n\nWeather News\n\nMassive sinkhole in England swallows canal boats, sparking rescue\n\n2 hours ago\n\nWeather News\n\nLargest wildlife overpass in North America opens across 6-lane highway\n\n25 minutes ago\n\nWeather News\n\n\u2028Los Angeles wildfires linked to spike in heart, lung emergencies\n\n3 days ago\n\nAstronomy\n\nSatellite ‘Crash Clock’ shows orbit 2.8 days from potential disaster\n\n5 days ago",
      'score': 0.86613256},
     {'title': 'Tokyo, Tokyo, Japan Weather Forecast - AccuWeather',
      'url': 'https://www.accuweather.com/en/jp/tokyo/226396/weather-forecast/226396',
      'content': 'Tokyo, Tokyo, Japan Weather Forecast, with current conditions, wind, air quality, and what to expect for the next 3 days.',
      'score': 0.66017234}]



This test demonstrates how the agent can access current information that wasn't available during training.

#### 2. Clothing Recommendation Tool



```python
@tool
def recommend_clothing(weather: str) -> str:
    """
    Returns a clothing recommendation based on the provided weather description.

    This function examines the input string for specific keywords or temperature indicators 
    (e.g., "snow", "freezing", "rain", "85°F") to suggest appropriate attire. It handles 
    common weather conditions like snow, rain, heat, and cold by providing simple and practical 
    clothing advice.

    :param weather: A brief description of the weather (e.g., "Overcast, 64.9°F")
    :return: A string with clothing recommendations suitable for the weather
    """
    weather = weather.lower()
    if "snow" in weather or "freezing" in weather:
        return "Wear a heavy coat, gloves, and boots."
    elif "rain" in weather or "wet" in weather:
        return "Bring a raincoat and waterproof shoes."
    elif "hot" in weather or "85" in weather:
        return "T-shirt, shorts, and sunscreen recommended."
    elif "cold" in weather or "50" in weather:
        return "Wear a warm jacket or sweater."
    else:
        return "A light jacket should be fine."
```

**Why this Tool Matters:**
- Demonstrates domain-specific reasoning
- Shows how tools can process and interpret data from other tools
- Illustrates the composability of ReAct systems

#### Creating the Tool Registry



```python
tools=[search_tool,recommend_clothing]

tools_by_name={ tool.name:tool for tool in tools}
```

This registry allows the agent to dynamically select and invoke the appropriate tool based on the task at hand.

## Setting Up the Language Model

### Initializing the AI Model



```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

model = ChatOpenAI(model="gpt-4o-mini")
```

We're using GPT-4o-mini as our reasoning engine. This model will:
- Analyze user queries
- Decide which tools to use
- Process tool results
- Generate final responses

### Creating the System Prompt



```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage,SystemMessage

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a helpful AI assistant that thinks step-by-step and uses tools when needed.

When responding to queries:
1. First, think about what information you need
2. Use available tools if you need current data or specific capabilities  
3. Provide clear, helpful responses based on your reasoning and any tool results

Always explain your thinking process to help users understand your approach.
"""),
    MessagesPlaceholder(variable_name="scratch_pad")
])
```

**The System Prompt's Role:**
- Defines the agent's behavior and personality
- Establishes the reasoning pattern (think → act → observe)
- Encourages transparency in the decision-making process

### Binding Tools to the Model



```python
model_react=chat_prompt|model.bind_tools(tools)
```

This creates a model that can:
- Understand when to use tools
- Generate properly formatted tool calls
- Process tool results in context

## Understanding Agent State

### What is Agent State?

In ReAct, state management is crucial, as the agent must maintain context across multiple reasoning and acting steps.



```python
from typing import (Annotated,Sequence,TypedDict)
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """The state of the agent."""

    # add_messages is a reducer
    # See https://langchain-ai.github.io/langgraph/concepts/low_level/#reducers
    messages: Annotated[Sequence[BaseMessage], add_messages]
```

**Key Concepts:**
- **State**: Contains the conversation history and context.
- **Reducer**: `add_messages` automatically handles adding new messages to the conversation.
- **Type Safety**: TypedDict ensures our state structure is well-defined.

### Demonstrating State Management



```python
# Example conversation flow:
state: AgentState = {"messages": []}

# append a message using the reducer properly
state["messages"] = add_messages(state["messages"], [HumanMessage(content="Hi")])
print("After greeting:", state["messages"])

# add another message (e.g. a question)
state["messages"] = add_messages(state["messages"], [HumanMessage(content="Weather in NYC?")])
print("After question:", state)
```

    After greeting: [HumanMessage(content='Hi', additional_kwargs={}, response_metadata={}, id='0305b5c9-70b4-46d1-97ba-929a5fce8afa')]
    After question: {'messages': [HumanMessage(content='Hi', additional_kwargs={}, response_metadata={}, id='0305b5c9-70b4-46d1-97ba-929a5fce8afa'), HumanMessage(content='Weather in NYC?', additional_kwargs={}, response_metadata={}, id='e30fb9b1-0047-4213-b675-cf72cdb4ed5e')]}


This demonstrates how the state accumulates context over the conversation.


## Manual ReAct Execution (Understanding the Flow)

Before building the automated graph, let's manually step through a ReAct cycle to understand what happens:

### Step 1: Initial Query Processing



```python
dummy_state: AgentState = {
    "messages": [HumanMessage( "What's the weather like in Zurich, and what should I wear based on the temperature?")]}

response = model_react.invoke({"scratch_pad":dummy_state["messages"]})

dummy_state["messages"]=add_messages(dummy_state["messages"],[response])
```

### Step 2: Tool Execution



```python
tool_call = response.tool_calls[-1]
print("Tool call:", tool_call)

tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
print("Tool result preview:", tool_result[0]['title'])

tool_message = ToolMessage(
    content=json.dumps(tool_result),
    name=tool_call["name"],
    tool_call_id=tool_call["id"]
)
dummy_state["messages"] = add_messages(dummy_state["messages"], [tool_message])
```

    Tool call: {'name': 'search_tool', 'args': {'query': 'current weather in Zurich'}, 'id': 'call_m45wdQPB3rseKJ9lUsL7HlEr', 'type': 'tool_call'}
    Tool result preview: Zurich weather in December 2025 - Weather25.com


**What Happens Here:**
1. Extract the tool call from the model's response.
2. Execute the tool using the specified arguments.
3. Create a ToolMessage containing the results.
4. Add the tool result to the conversation state.


### Step 3: Processing Results and Next Action



```python
response = model_react.invoke({"scratch_pad": dummy_state["messages"]})
dummy_state['messages'] = add_messages(dummy_state['messages'], [response])

# check if the model wants to use another tool
if response.tool_calls:
    tool_call = response.tool_calls[0]
    tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
    tool_message = ToolMessage(
        content=json.dumps(tool_result),
        name=tool_call["name"],
        tool_call_id=tool_call["id"]
    )
    dummy_state['messages'] = add_messages(dummy_state['messages'], [tool_message])
```

**What Happens Here:**
1. The model processes the search results.
2. It realizes it needs to use the clothing recommendation tool.
3. It extracts weather information and calls the clothing tool.
4. It receives clothing recommendations based on the weather data.


### Step 4: Final Response Generation



```python
response = model_react.invoke({"scratch_pad": dummy_state["messages"]})
print("Final response generated:", response.content is not None)
print("More tools needed:", bool(response.tool_calls))
```

    Final response generated: True
    More tools needed: False


**What Happens Here:**
1. The model has all necessary information.
2. It synthesizes weather data and clothing recommendations.
3. It generates a comprehensive response to the user.
4. No more tool calls needed—the reasoning cycle is complete.


## Automating ReAct with Graphs

### Why Use Graphs?

Manual ReAct execution is educational but impractical for real applications. LangGraph automates this process with a state machine that handles the reasoning loop automatically.

### Building the Core Functions

#### Tool Execution Node



```python
def tool_node(state: AgentState):
    """Execute all tool calls from the last message in the state."""
    outputs = []
    for tool_call in state["messages"][-1].tool_calls:
        tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        outputs.append(
            ToolMessage(
                content=json.dumps(tool_result),
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )
    return {"messages": outputs}
```

**Function Purpose:**
- Automatically execute all tool calls from the model
- Handle multiple simultaneous tool calls
- Return properly formatted tool messages


#### Model Invocation Node



```python
def call_model(state: AgentState):
    """Invoke the model with the current conversation state."""
    response = model_react.invoke({"scratch_pad": state["messages"]})
    return {"messages": [response]}
```

**Function Purpose:**
- Call the ReAct-enabled model
- Pass the full conversation context
- Return the model's response (which may include tool calls)

#### Decision Logic



```python
def should_continue(state: AgentState):
    """Determine whether to continue with tool use or end the conversation."""
    messages = state["messages"]
    last_message = messages[-1]
    # If there is no function call, then we finish
    if not last_message.tool_calls:
        return "end"
    # Otherwise if there is, we continue
    else:
        return "continue"
```

**Function Purpose:**
- Implement the control flow logic
- Decide whether the agent needs to use more tools
- Route the conversation to either tool execution or completion

### Constructing the State Graph



```python
from langgraph.graph import StateGraph, END

# Define a new graph
workflow = StateGraph(AgentState)

# Define the two nodes we will cycle between
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

# Add edges between nodes
workflow.add_edge("tools", "agent")  # After tools, always go back to agent

# Add conditional logic
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",  # If tools needed, go to tools node
        "end": END,          # If done, end the conversation
    },
)

# Set entry point
workflow.set_entry_point("agent")

# Compile the graph
graph = workflow.compile()
```

**Graph Structure Explained:**
1. **Agent Node**: Where reasoning happens and tool calls are generated.
2. **Tools Node**: Where tool execution occurs.
3. **Conditional Edge**: Determines whether to continue or finish.
4. **Entry Point**: Conversation always starts with the agent reasoning.
### Visualizing the Graph



```python
from IPython.display import Image, display

try:
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception:
    # This requires some extra dependencies and is optional
    pass
```


    
![png](output_49_0.png)
    


This visualization shows the flow: Agent → Decision → Tools → Agent → Decision → End


## Running the Complete ReAct Agent

### Final Execution



```python
def print_stream(stream):
    """Helper function for formatting the stream nicely."""
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages": [HumanMessage(content="What's the weather like in Zurich, and what should I wear based on the temperature?")]}

print_stream(graph.stream(inputs, stream_mode="values"))
```

    ================================[1m Human Message [0m=================================
    
    What's the weather like in Zurich, and what should I wear based on the temperature?
    ==================================[1m Ai Message [0m==================================
    Tool Calls:
      search_tool (call_RUebDeMlBnEohfjTtzAYWB2y)
     Call ID: call_RUebDeMlBnEohfjTtzAYWB2y
      Args:
        query: current weather in Zurich
    =================================[1m Tool Message [0m=================================
    Name: search_tool
    
    [{"title": "Zurich weather in December 2025 - Weather25.com", "url": "https://www.weather25.com/europe/switzerland/zurich?page=month&month=December", "content": "weather25.com\nSearch\nweather in Switzerland\nRemove from your favorite locations\nAdd to my locations\nShare\nweather in Switzerland\n\n# Zurich weather in December 2025\n\nOvercast\nOvercast\nHeavy snow\nMist\nPartly cloudy\nMist\nOvercast\nOvercast\nModerate snow\nLight freezing rain\nMist\nMist\nMist\nMist\n\n## \ud83c\udf28\ufe0f Snowy days in Zurich 2025 (December)\n\nOverall on the next 14 days there will be 2 days with snow in Zurich and a total of 1.9 cm of snow.  \n It will be snowy on the following days: [...] | 14 Moderate rain 5\u00b0 /0\u00b0 | 15 Light drizzle 5\u00b0 /1\u00b0 | 16 Sunny 5\u00b0 /0\u00b0 | 17 Overcast 5\u00b0 /-1\u00b0 | 18 Overcast 6\u00b0 /0\u00b0 | 19 Freezing fog 6\u00b0 /-1\u00b0 | 20 Mist 5\u00b0 /0\u00b0 |\n| 21 Light rain 5\u00b0 /0\u00b0 | 22 Overcast 6\u00b0 /1\u00b0 | 23 Overcast 5\u00b0 /0\u00b0 | 24 Heavy snow 2\u00b0 /-2\u00b0 | 25 Mist 2\u00b0 /-3\u00b0 | 26 Partly cloudy 4\u00b0 /-3\u00b0 | 27 Mist 3\u00b0 /-3\u00b0 |\n| 28 Overcast 1\u00b0 /-3\u00b0 | 29 Overcast 2\u00b0 /-1\u00b0 | 30 Moderate snow -1\u00b0 /-3\u00b0 | 31 Light freezing rain -2\u00b0 /-5\u00b0 |  |  |  | [...] | Sun | Mon | Tue | Wed | Thu | Fri | Sat |\n ---  ---  --- \n|  | 1 Heavy snow 4\u00b0 /0\u00b0 | 2 Moderate snow 3\u00b0 /-1\u00b0 | 3 Mist 3\u00b0 /-3\u00b0 | 4 Sunny 3\u00b0 /-2\u00b0 | 5 Partly cloudy 3\u00b0 /-1\u00b0 | 6 Light snow showers 4\u00b0 /0\u00b0 |\n| 7 Moderate rain 4\u00b0 /-1\u00b0 | 8 Partly cloudy 4\u00b0 /0\u00b0 | 9 Heavy snow 4\u00b0 /1\u00b0 | 10 Moderate or heavy snow showers 4\u00b0 /-1\u00b0 | 11 Overcast 4\u00b0 /0\u00b0 | 12 Mist 4\u00b0 /-1\u00b0 | 13 Moderate or heavy snow with thunder 4\u00b0 /-2\u00b0 |", "score": 0.902481}, {"title": "2025 - Zurich, Zurich, Switzerland Monthly Weather | AccuWeather", "url": "https://www.accuweather.com/en/ch/zurich/316622/december-weather/316622", "content": "# Zurich, Zurich\n\nZurich\n\nZurich\n\n## Around the Globe\n\nAround the Globe\n\n### Hurricane Tracker\n\n### Severe Weather\n\n### Radar & Maps\n\n### News & Features\n\n### Astronomy\n\n### Business\n\n### Climate\n\n### Health\n\n### Recreation\n\n### Sports\n\n### Travel\n\n### Warnings\n\n### Data Suite\n\n### Forensics\n\n### Advertising\n\n### Superior Accuracy\u2122\n\n### Video\n\n## Monthly\n\n## December\n\n## 2025\n\n## Daily\n\n## Temperature Graph\n\n## Further Ahead\n\nFurther Ahead\n\n### January 2026\n\n### February 2026\n\n### March 2026 [...] ## Around the Globe\n\nAround the Globe\n\n### Hurricane Tracker\n\n### Severe Weather\n\n### Radar & Maps\n\n### News\n\n### Video\n\nTop Stories\n\nWeather Forecasts\n\nWarmest Christmas on record likely in part of US\n\n24 minutes ago\n\nSevere Weather\n\n2nd atmospheric river to flood California with firehose of rain\n\n15 minutes ago\n\nRecreation\n\nOldest National Park Service ranger Betty Reid Soskin dies at 104\n\n4 hours ago\n\nWinter Weather\n\nWintry storms coming to Northeast through Christmas week\n\n26 minutes ago [...] Weather Forecasts\n\nChristmas week US travelers to face stormy weather on West Coast\n\n22 hours ago\n\nFeatured Stories\n\nWeather News\n\nMassive sinkhole in England swallows canal boats, sparking rescue\n\n3 hours ago\n\nWeather News\n\nLargest wildlife overpass in North America opens across 6-lane highway\n\n48 minutes ago\n\nWeather News\n\n\u2028Los Angeles wildfires linked to spike in heart, lung emergencies\n\n3 days ago\n\nAstronomy\n\nSatellite \u2018Crash Clock\u2019 shows orbit 2.8 days from potential disaster\n\n5 days ago", "score": 0.560566}, {"title": "Weather Forecast and Conditions for Z\u00fcrich, Z\u00fcrich, Switzerland", "url": "https://weather.com/weather/today/l/151d93a8aa1a5fa8c93142a2499b472960ea57c494977eecdd6810dabed490df", "content": "\u00a9 The Weather Company, LLC 2025\n\nExplore Georgia\nEssential Accessibility [...] ## How To Stop Your Radiator From Shrieking Like A Demogorgon\n\n0:51\n\n## Your Holiday Allergies Might Be Christmas Tree Syndrome\n\n0:33\n\n## Smokeless Fire Pits: So Hot Right Now\n\n0:38\n\n## Climate Change Is Threatening Your Favorite Holiday Flavors\n\n1:54\n\n## How To Stop Your Radiator From Shrieking Like A Demogorgon\n\n0:51\n\n## Your Holiday Allergies Might Be Christmas Tree Syndrome\n\n0:33\n\n## Smokeless Fire Pits: So Hot Right Now\n\n0:38\n\n## Editor's Pick\n\n## White Christmas Forecast Map [...] Some recently buried in snow may have bare ground by Christmas morning due to two main factors leading up to the holiday. Here's our latest outlook.\n\n## Keeping You Healthy\n\n## Winter Norovirus Numbers On The Rise Again\n\n0:47\n\n## Why You're Always Cold (Hint: It's Not The Weather)\n\n0:24\n\n## Your Holiday Allergies Might Be Christmas Tree Syndrome\n\n0:33\n\n## How Cold Weather Can Boost Your Athletic Performance\n\n2:26\n\n## Product Reviews & Deals", "score": 0.3109459}, {"title": "10-Day Weather Forecast for Langstrasse, Z\u00fcrich 8004, Switzerland", "url": "https://weather.com/weather/tenday/l/Langstrasse+Z%C3%BCrich+8004+Switzerland?canonicalCityId=073a99a62e75812ec385c6da3cc46f95", "content": "Overcast. Low 32F. Winds light and variable. undefined. Heads-up. 2 Hubs To See Worst Travel Day Monday. Humidity96%. UV Index0 of 11.", "score": 0.2927676}, {"title": "Zurich, Zurich, Switzerland Weather Forecast - AccuWeather", "url": "https://www.accuweather.com/en/ch/zurich/316622/weather-forecast/316622", "content": "Zurich, Zurich, Switzerland Weather Forecast, with current conditions, wind, air quality, and what to expect for the next 3 days.", "score": 0.2619917}]
    ==================================[1m Ai Message [0m==================================
    Tool Calls:
      recommend_clothing (call_mb62XBiNYsaZs5XHdAIvneCQ)
     Call ID: call_mb62XBiNYsaZs5XHdAIvneCQ
      Args:
        weather: Overcast, 5°C
    =================================[1m Tool Message [0m=================================
    Name: recommend_clothing
    
    "A light jacket should be fine."
    ==================================[1m Ai Message [0m==================================
    
    The current weather in Zurich is overcast with a temperature of around 5°C. Based on this weather condition, I recommend that you wear a light jacket to stay comfortable.


**What You'll See:**
1. **Initial Reasoning**: Agent analyzes the query.
2. **Tool Call 1**: Searches for Zurich weather.
3. **Tool Result Processing**: Agent examines weather data.
4. **Tool Call 2**: Gets clothing recommendations.
5. **Final Synthesis**: Agent combines all information into a helpful response.


### The Complete ReAct Cycle

The final execution demonstrates the full ReAct pattern:

1. **Reasoning**: "I need current weather data for Zurich".
2. **Acting**: Calls search_tool("Zurich weather today").
3. **Observing**: Processes search results, extracts temperature.
4. **Reasoning**: "Now I need clothing recommendations for this temperature".
5. **Acting**: Calls recommend_clothing("temperature from search").
6. **Observing**: Gets clothing suggestions.
7. **Reasoning**: "I can now provide a complete answer".
8. **Final Response**: Synthesizes weather info and clothing recommendations.


## Key Takeaways


### What Makes ReAct Powerful

1. **Transparency**: You can see the agent's reasoning process.
2. **Adaptability**: The agent can handle unexpected results and change course.
3. **Extensibility**: It's easy to add new tools and capabilities.
4. **Reliability**: The structured approach reduces hallucination and improves accuracy


### Best Practices

1. **Tool Design**: Make tools focused and reliable.
2. **Error Handling**: Plan for tool failures and unexpected results.
3. **Context Management**: Keep state manageable and relevant.
4. **User Experience**: Provide clear feedback about what the agent is doing.

The ReAct framework represents a significant step toward more capable and trustworthy AI agents that can reason through complex problems and take meaningful actions in the real world.


# Exercises

Now it's time to put your ReAct knowledge into practice! These exercises will help you build your own tools and extend the agent's capabilities.


## Exercise 1 - Build a Calculator Tool

**Objective:** Create a mathematical calculator tool that can handle complex calculations.

Your task is to create a calculator tool that can perform mathematical operations. This tool should be able to handle expressions like "2 + 3 * 4", "sqrt(16)", and "sin(π/2)".

### Instructions:
1. Create a tool called `calculator_tool` using the `@tool` decorator.
2. The tool should accept a mathematical expression as a string.
3. Use Python's `eval()` function carefully (or better yet, use the `ast` module for safety).
4. Test your tool with various mathematical expressions.
5. Add your tool to the tools list and test it with the ReAct agent.

### Starter Code:



```python
import math
import ast
import operator

@tool
def calculator_tool(expression: str) -> str:
    """
    Safely evaluate mathematical expressions.
    
    :param expression: A mathematical expression as a string (e.g., "2 + 3 * 4")
    :return: The result of the calculation
    """
    # TODO: Implement safe mathematical evaluation
    # Hint: You can use ast.literal_eval for simple expressions
    # or create a safe evaluator for more complex math
    pass

# TODO: Add calculator_tool to your tools list
# TODO: Test with the agent: "What's 15% of 250 plus the square root of 144?"
```

## Exercise 2 - Create a News Summary Tool

**Objective:** Build a tool that can fetch and summarize recent news articles.

Create a news summarization tool that works with the existing search functionality. This tool should take search results and create concise summaries of news articles.

### Instructions:
1. Create a `news_summarizer_tool` that takes news content and creates summaries.
2. The tool should extract key information: headline, date, main points.
3. Format the output in a readable way.
4. Test it by asking the agent to "search for recent AI news and summarize the top 3 articles".

### Starter Code:



```python
@tool
def news_summarizer_tool(news_content: str) -> str:
    """
    Summarize news articles from search results.
    
    :param news_content: Raw news content or search results
    :return: A formatted summary of the news
    """
    # TODO: Parse the news content
    # TODO: Extract key information (headlines, dates, main points)
    # TODO: Format into a readable summary
    # Hint: You might want to split by articles and process each one
    pass

# TODO: Add to tools list and test with:
# "Find recent news about artificial intelligence and give me a summary"
```

## Testing Your Solutions

For each exercise, test your implementation with these commands:



```python
# Exercise 1 Test
inputs = {"messages": [HumanMessage(content="Calculate 15% of 250 plus the square root of 144")]}
print_stream(graph.stream(inputs, stream_mode="values"))
```

    ================================[1m Human Message [0m=================================
    
    Calculate 15% of 250 plus the square root of 144
    ==================================[1m Ai Message [0m==================================
    
    To solve the expression \( 15\% \) of \( 250 \) plus the square root of \( 144 \), we can break it down into two parts.
    
    1. **Calculate 15% of 250**:
       \[
       15\% \text{ of } 250 = \frac{15}{100} \times 250 = 37.5
       \]
    
    2. **Calculate the square root of 144**:
       \[
       \sqrt{144} = 12
       \]
    
    Now, we add these two results together:
    \[
    37.5 + 12 = 49.5
    \]
    
    Therefore, the final result is \( 49.5 \).



```python
# Exercise 2 Test  
inputs = {"messages": [HumanMessage(content="Find recent AI news and summarize the top 3 articles")]}
print_stream(graph.stream(inputs, stream_mode="values"))
```

    ================================[1m Human Message [0m=================================
    
    Find recent AI news and summarize the top 3 articles
    ==================================[1m Ai Message [0m==================================
    Tool Calls:
      search_tool (call_GISFQSL6j2dWTB14EAYn66pB)
     Call ID: call_GISFQSL6j2dWTB14EAYn66pB
      Args:
        query: AI news
        options: {'sort': 'recent'}
    =================================[1m Tool Message [0m=================================
    Name: search_tool
    
    [{"title": "The Latest AI News and AI Breakthroughs that Matter Most", "url": "https://www.crescendo.ai/news/latest-ai-news-and-updates", "content": "Summary: Britain's Channel 4 has launched an AI-generated news presenter named \"Arti\" to read dispatches on its social media channels, marking a first in UK television history. The digital avatar was created using a combination of generative video and voice synthesis technologies. The broadcaster described the move as an innovative experiment for digital audiences, but it has immediately sparked a debate about the role of automation in journalism and its potential implications for human [...] Date: December 14, 2025Summary: OpenAI has announced the \"OpenAI Academy for News Organizations,\" a new initiative designed to provide journalists and media outlets with the tools and training necessary to integrate AI into their workflows. The program offers financial grants, technical support, and access to OpenAI's latest models to help newsrooms automate administrative tasks and enhance investigative research. This move comes as part of a broader effort to build collaborative relationships [...] presenters and the credibility of broadcast news.Source: DesignRush", "score": 0.99783427}, {"title": "AI News | Latest News | Insights Powering AI-Driven Business ...", "url": "https://www.artificialintelligence-news.com/", "content": "Tesco signs three-year AI deal centred on customer experience\n\nImage 41\n\nAI News\n\nDecember 19, 2025\n\nMarketing agencies using AI in workflows serve more clients\n\nImage 42\n\nAI News\n\nDecember 19, 2025\n\n50,000 Copilot licences for Indian service companies\n\nImage 43\n\nMarketing Tech News\n\nDecember 17, 2025\n\nWhy AI agents are moving into enterprise marketing operations\n\nImage 44\n\nDeveloper Tech News\n\nDecember 12, 2025\n\nOpenAI sharpens developer focus with GPT-5.2\n\nImage 45\n\nInternet of Things News [...] Features\n           Deep Dives\n           Interviews\n           Opinion\n           Special Reports & Series\n\n       Sponsored Content\n       TechEx Events\n       All Categories\n\n   Events\n   Resources\n       All Resources\n       On Demand Webinars\n       Exclusive Videos\n\n   More\n       About AI News\n       Advertise\n       Contact Us\n\nSearch \n\n\n           Reinforcement Learning [...] Explore All\n   Developer\n   IoT News\n   MarketingTech\n   CloudTech\n   Telecoms\n   TechHQ\n   TechWire Asia\n\nAI News is part of TechForge\n\nImage 47\n\nManage consent\n\nNotifications", "score": 0.9926542}, {"title": "AI Magazine: Home of AI and Artificial Intelligence News", "url": "https://aimagazine.com/", "content": "AI Magazine connects the leading AI executives of the world's largest brands. Our platform serves as a digital hub for connecting industry leaders, covering a wide range of services including media and advertising, events, research reports, demand generation, information, and data services. With our comprehensive approach, we strive to provide timely and valuable insights into best practices, fostering innovation and collaboration within the AI community. Join us today to shape the future for [...] generations to come. [...] News & Articles ArticlesNewsInterviewsTop 10VideosIndustry Events   \n       Magazines AI MagazineTechnology MagazineCyber Magazine   \n       Reports & Whitepapers Company Reports   \n       Topics Artificial IntelligenceApplicationsAR & VRData & AnalyticsInfrastructureMachine LearningTechnology   \n       Webinars\n       AI LIVE\n       Advertise\n       Editorial\n    \n\nLogin\n\nRegister\n\n       Socials LinkedInTwitterFacebookInstagramYouTubeMedium   \n       Login Register    \n\nImage 3", "score": 0.9908744}, {"title": "Artificial Intelligence - AI News", "url": "https://www.reuters.com/technology/artificial-intelligence/", "content": "AI News | Latest Headlines and Developments | Reuters\n\nSkip to main content\n\nReport AdImage 1\n\nExclusive news, data and analytics for financial market professionals Learn more about Refinitiv\n\n for a new startup that would value the AI firm at about 3 billion euros ahead of its official launch, the Financial Times reported on Thursday.\n\n, opens new tab\n\nStay Informed\n\n   Download the App (iOS), opens new tab\n   Download the App (Android), opens new tab\n   Newsletters\n   Subscribe [...] Information you can trust\n\nReuters, the news and media division of Thomson Reuters, is the world\u2019s largest multimedia news provider, reaching billions of people worldwide every day. Reuters provides business, financial, national and international news to professionals via desktop terminals, the world's media organizations, industry events and directly to consumers.\n\nFollow Us\n\n   \n\nAll quotes delayed a minimum of 15 minutes. See here for a list of exchanges and delays. [...] Cookies, opens new tab\n   Terms & Conditions\n   Privacy, opens new tab\n   Copyright, opens new tab\n   Digital Accessibility, opens new tab\n   Corrections\n   Data Disclosure and Sources, opens new tab\n   Site Feedback, opens new tab\n   Manage Cookies;)\n\n\u00a9 2025 Reuters. All rights reserved\n\nImage 44: dot image pixel", "score": 0.96691406}, {"title": "AI News & Artificial Intelligence | TechCrunch", "url": "https://techcrunch.com/category/artificial-intelligence/", "content": "Some areas of this page may shift around if you resize the browser window. Be sure to check heading and document order. [...] ### Google launches Gemini 3 Flash, makes it the default model in the Gemini app\n\n       Ivan Mehta\n\n   \n### Coursera and Udemy enter a merger agreement valued at around $2.5B\n\n       Lauren Forristal\n\n   \n### Google\u2019s vibe-coding tool Opal comes to Gemini\n\n       Sarah Perez\n\n   \n### Google tests an email-based productivity assistant\n\n       Ivan Mehta\n\n   \n### Hacking group says it\u2019s extorting Pornhub after stealing users\u2019 viewing data\n\n       Lorenzo Franceschi-Bicchierai\n\n\u2715 [...] Videos\n\nPartner Content\n\nTechCrunch Brand Studio\n\nCrunchboard\n\nContact Us\n\nAI\n==\n\nNews coverage on artificial intelligence and machine learning tech, the companies building them, and the ethical issues AI raises today. This encompasses generative AI, including large language models, text-to-image and text-to-video models; speech recognition and generation; and predictive analytics.\n\n  \n\n Headlines Only \n\n Load More \n\n   \nImage 3: Screenshot of Waymo vehicle stalled in San Francisco", "score": 0.96210754}]
    ==================================[1m Ai Message [0m==================================
    Tool Calls:
      search_tool (call_5Uw1WbTx3pGe7EUUBL17ARhz)
     Call ID: call_5Uw1WbTx3pGe7EUUBL17ARhz
      Args:
        query: AI-generated news presenter Channel 4 Arti
      search_tool (call_gWZ70UnDEAWqKXYPOZsxn6HM)
     Call ID: call_gWZ70UnDEAWqKXYPOZsxn6HM
      Args:
        query: OpenAI Academy for News Organizations initiative
    =================================[1m Tool Message [0m=================================
    Name: search_tool
    
    [{"title": "Global OpenAI Academy for News Organizations Launches to ...", "url": "https://www.youtube.com/watch?v=K3YIVLMjuyg", "content": "A major new initiative is bringing AI straight into the newsroom. The OpenAI Academy for News Organizations is a practical, hands-on learning hub for journalists, editors, and publishers, offering on-demand training, courses like AI Essentials, open source toolkits, and real-world use cases for research and reporting. The project centers on Responsible Use, helping newsrooms build ethical frameworks and internal guardrails, while aiming to connect hundreds of millions of AI users with [...] Why it matters\nThis initiative is designed to help preserve fact-based reporting as a pillar of democracy while letting newsrooms explore efficiency gains, deeper data analysis, and new investigative methods. But it also forces a key question for the industry and for all of us: will AI become journalism\u2019s most powerful tool, or its greatest challenge? [...] # Global OpenAI Academy for News Organizations Launches to Train Newsrooms in Responsible AI\n## AutoContent API\n116 subscribers", "score": 0.9485422}, {"title": "OpenAI launches academy for news orgs to train journalists on ...", "url": "https://yourstory.com/ai-story/openai-academy-for-news-organisations-launch-2025", "content": "OpenAI has launched the OpenAI Academy for News Organisations, a learning hub aimed at helping journalists, editors and publishers adopt artificial intelligence in day\u2011to\u2011day workflows.\n\nThe initiative, introduced on 17 December 2025, packages training, playbooks and real\u2011world newsroom examples to support reporting, production and business operations. [...] Advertise with us\n\nNews\n\n# OpenAI launches academy for news orgs to train journalists on practical AI\n\n## The new learning hub promises on\u2011demand courses, playbooks and responsible\u2011use guidance for editors and reporters, launched on 17 December 2025\n\nNucleus\\_AI3117 Stories\n\nThursday December 18, 2025, 2 min Read [...] OpenAI said the Academy builds on its collaborations with the American Journalism Project and The Lenfest Institute. The company also referenced partnerships with publishers including News Corp, Axios, the Financial Times, Cond\u00e9 Nast and Hearst, and industry groups such as WAN\u2011IFRA and INMA, with content available in more than 20 languages.\n\nThe company added that ChatGPT serves more than 800 million weekly users, a scale that news organisations are keen to tap for audience reach.", "score": 0.9242583}, {"title": "OpenAI Launches Global 'Academy for News Organizations' to ...", "url": "https://markets.financialcontent.com/stocks/article/tokenring-2025-12-18-openai-launches-global-academy-for-news-organizations-to-reshape-the-future-of-journalism", "content": "## Summary and Final Thoughts\n\nThe launch of the OpenAI Academy for News Organizations represents a landmark moment in the evolution of the media. It is a recognition that the future of journalism is inextricably linked to the development of artificial intelligence. By providing free access to advanced tools like the MCP Kit and specialized GPTs, OpenAI is attempting to bridge a widening digital divide between tech-savvy global outlets and local newsrooms. [...] In a move that signals a deepening alliance between the creators of artificial intelligence and the traditional media industry, OpenAI officially launched the \"OpenAI Academy for News Organizations\" on December 17, 2025. Unveiled during the AI and Journalism Summit in New York\u2014a collaborative event held with the Brown Institute for Media Innovation and Hearst\u2014the Academy is a comprehensive, free digital learning hub designed to equip journalists and media executives with the technical skills [...] The launch comes at a critical juncture for the media industry, which has struggled with declining revenues and the disruptive pressure of generative AI. By offering a structured curriculum and technical toolkits, OpenAI aims to position its technology as a foundational pillar for media sustainability rather than a threat to its existence. The initiative marks a significant shift from simple licensing deals to a more integrated \"ecosystem\" approach, where OpenAI provides the very infrastructure", "score": 0.8775715}, {"title": "Introducing OpenAI Academy for News Organizations", "url": "https://openai.com/index/openai-academy-for-news-organizations/", "content": "The OpenAI Academy for News Organizations builds on years of collaboration with the journalism community, including our ongoing work with American Journalism Project and The Lenfest Institute to support local news organizations as they responsibly adopt AI to assist in critical newsroom research and investigative work, accelerate product development, and explore new ways of using AI to improve business sustainability. Those efforts, alongside partnerships with publishers and industry groups [...] We shared this initiative yesterday at the AI and Journalism Summit\u2060(opens in a new window), which we co-hosted with the Brown Institute for Media Innovation and Hearst, which brought together leaders from the newsroom, academic, and technology community. The OpenAI Academy for News Organizations goes live today with hands-on training, playbooks, and real-world examples that help teams save time and focus on high-impact journalism \u2013 from reporting and fact-gathering, to the business and [...] We\u2019re building on our partnership with the American Journalism Project\u2060(opens in a new window) and The Lenfest Institute for Journalism\u2060(opens in a new window) to launch OpenAI Academy for News Organizations\u2060(opens in a new window), a new learning hub for journalists, editors, and publishers using AI.", "score": 0.87681407}, {"title": "OpenAI Launches Free AI Academy for Journalists - YouTube", "url": "https://www.youtube.com/shorts/JlHLOZ2_PkU", "content": "OpenAI just dropped something massive for the journalism industry \u2013 and it could change everything about how news gets reported in the AI era.\nThey've launched a completely free Academy for News Organizations, and this isn't just another generic AI course. This is specifically designed to help journalists and newsrooms navigate the biggest challenge they're facing right now: how to use AI tools without compromising the credibility and ethical standards that journalism depends on. [...] What's really interesting is that this initiative recognizes journalism's unique position. Unlike other industries, news organizations can't afford to get things wrong. Their entire business model depends on trust and credibility. This program seems designed to help them harness AI's power for things like data analysis, research assistance, and workflow optimization while maintaining the rigorous standards that quality journalism requires. [...] Here's what makes this different. You're getting expert-led training that shows reporters how to research faster and more efficiently, technical playbooks that break down exactly how to implement AI responsibly, and ready-to-use policy templates that help newsrooms establish clear ethical guidelines. This is practical, hands-on stuff that news organizations can actually use starting today.", "score": 0.846159}]
    ==================================[1m Ai Message [0m==================================
    
    Here are summaries of the top three recent articles on AI news:
    
    1. **Channel 4's AI News Presenter "Arti"**
       - **Summary**: UK's Channel 4 has introduced "Arti," an AI-generated news presenter using generative video and voice synthesis technologies. Arti debuted in a show titled "Will AI Take My Job?", with the goal of sparking discussions about AI's role in journalism. Most viewers were unaware of its AI nature until revealed at the end of the broadcast, leading to a conversation about trust, the automation of journalism, and AI's capabilities in presenting news. The broadcaster clarified that it does not intend to replace human journalists but sees AI as a tool for specific tasks.
       - **Read more**: [Meet "Arti"](https://geniusaibuilder.com/meet-arti-the-ai-news-anchor-revolutionizing-broadcasting-and-sparking-debate)
    
    2. **OpenAI Academy for News Organizations**
       - **Summary**: OpenAI has launched the "OpenAI Academy for News Organizations," a hub designed to train journalists in the effective use of AI in newsrooms. Launched on December 17, 2025, this initiative provides on-demand training, courses, and toolkits focused on responsible AI use. The aim is to enhance journalism's integrity while exploring AI's potential benefits, prompting questions about its role in preserving fact-based reporting amid challenges in the industry.
       - **Read more**: [OpenAI launches academy](https://yourstory.com/ai-story/openai-academy-for-news-organisations-launch-2025)
    
    3. **AI and Journalism: A New Partnership**
       - **Summary**: The OpenAI Academy aims to bridge the knowledge gap within the journalism industry regarding AI technology. By offering training and support, it seeks to empower news organizations to harness AI for efficiency and better reporting practices, all while maintaining ethical standards that are crucial for credibility. The initiative reflects a collaborative effort between OpenAI and several key journalism bodies to support ethical AI adoption in media.
       - **Read more**: [OpenAI Launches Global Academy for News Organizations](https://markets.financialcontent.com/stocks/article/tokenring-2025-12-18-openai-launches-global-academy-for-news-organizations-to-reshape-the-future-of-journalism)
    
    These articles highlight key developments in the intersection of AI and journalism, showcasing both technological advancements and the ongoing ethical discussions surrounding them.



```python

```
