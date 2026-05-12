from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI 
# from langchain_tavily import TavilySearch
from tavily import TavilyClient

class Source(BaseModel):
    """Schema for a source used by agent"""

    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer:str = Field(description="The agent's answer to query")
    sources: List[Source] = Field(default_factory=list,description="List of sources used to generate the answer")

load_dotenv()
tavily = TavilyClient()


# this convert the langchain tool
@tool
def search(query:str)->str:
    """
    Tool that searched over the internet.
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"searching for {query}")
    return  tavily.search(query=query)
    # return TavilySearch(query=query)



llm = ChatOpenAI(model="gpt-5")
tools = [search]
# or
# tools = [TavilySearch()]
agent = create_agent(model=llm,tools=tools,response_format=AgentResponse)
def main():
    print("Hello from langchain aget") 
    result = agent.invoke({"messages":HumanMessage(content="Search top 10 flats, garia, kolkata, near kavi najrul metro. Clients requirement is 3rd and 4th floor budget under 50Lakhs, 60lakhs, from 900 square foot to 1100 square foot")})
    print(result)

if __name__ == "__main__":
    main()
