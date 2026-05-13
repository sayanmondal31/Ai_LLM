from dotenv import load_dotenv
# from _typeshed import OpenBinaryMode

load_dotenv()

import ollama

from langsmith import traceable

MAX_ITERATION = 10
MODEL = "qwen3:1.7b"



# ----------- Tools (Langchain @tool decorator) -------
@traceable(run_type="tool")
def get_product_price(product:str)->float:
     """Look up the price of a product in the catalog.
     Availble tiers: bronze, silver, gold.
     """
     print(f"   >> Executing get_product_price(product='{product}')")
     prices = {"laptop": 1299.99,"headphones":195.95,"keyboard":89.50}
     return prices.get(product,0) # 0 represents if prodduct isn't listed then return 0

@traceable(run_type="tool")
def apply_discount(price:float,discount_tier:str)->float:
     """
     Apply a discount tier to price and return the final price.
     Available tiers: bronze, silver, gold.
     """

     print(f"  >>Executing apply_discount(price='{price}',discount_tier='{discount_tier}')")
     discount_percentage = {"bronze":5,"silver":12,"gold":23}
     discount = discount_percentage.get(discount_tier,0)
     return round(price * (1 - discount / 100),2) # 2-> represents 2 precision


tools_for_llm = [
     {
          "type": "function",
          "function":{
               "name": "get_product_price",
               "description": "Look up the price of a product in the catalog. Availble tiers: bronze, silver, gold.",
               "parameters":{
                    "type":"object",
                    "properties":{
                         "product":{
                              "type":"string",
                              "description":"The name of the product to look up."
                         }
                    },
                    "required":["product"]
               }
               
          }
     },
     {
          "type": "function",
          "function":{
               "name": "apply_discount",
               "description": "Apply a discount tier to price and return the final price. Available tiers: bronze, silver, gold.",
               "parameters":{
                    "type":"object",
                    "properties":{
                         "price":{
                              "type":"number",
                              "description":"The price to apply the discount to."
                         },
                         "discount_tier":{
                              "type":"string",
                              "description":"The discount tier to apply (bronze, silver, gold)."
                         }
                    },
                    "required":["price","discount_tier"]
               }
          }
     }
     
]


# -------Helper: trace ollama call
# without langchain, we must mannually trace LLM calls for langsmith
@traceable(name="Ollama chat",run_type="llm")
def ollama_chat_traces(messages):
     return ollama.chat(model=MODEL,tools=tools_for_llm, messages=messages)

     
# --- Agent Loop ---
@traceable(name="Ollama Agent Loop")
def run_Agent(question:str):
     # tools = [get_product_price,apply_discount]
     tools_dict = {
          "get_product_price":get_product_price,
          "apply_discount":apply_discount
     }
     
    
     print(f"Question: {question}")
     print("=" * 60)

     messages = [
          {
               "role":"system",
               "content":(
                    "You are a helpful shopping assistant."
                    "You have access to a product catalog tool"
                    "and a discount tool.\n\n"
                    "STRICT RULES - you must follow these exactly:\n"
                    "1. Never guess ot assume any product price."
                    "You MUST call get_product_price first ti get the real price.\n"
                    "2.Only call apply_discount AFTER you have received"
                    "a price from get_product_price. Pass the exact price"
                    "returned by get_product_price - do NOT pass a made-up number.\n"
                    "3. NEVER calculate discounts yourself using math"
                    "Always use the apply_discount tool.\n"
                    "4. If the user does not specify a discount tier, "
                    "ask them which tier to use - do NOT assume one."
               )
          },
          {"role":"user","content":question}
     ]

     for iteration in range(1, MAX_ITERATION):
          print(f"\n---Iteration {iteration}")

          response = ollama_chat_traces(messages=messages)
          ai_message = response.message

          tool_calls = ai_message.tool_calls

          if not tool_calls:
               print(f"\nFinal Answer: {ai_message.content}")
               return ai_message.content

          # process only the FIRST tool call - force one tool per iteration
          tool_call = tool_calls[0]
          tool_name = tool_call.function.name
          tool_args = tool_call.function.arguments

          print(f". [Tool Selected] {tool_name} with args: {tool_args}")

          tool_to_use = tools_dict.get(tool_name) 
          # in langchain tool_to_use is actually invoke

          if tool_to_use is None:
               raise ValueError(f"Tool '{tool_name}' not found")
          
          observation = tool_to_use(**tool_args) #providing dictionary

          print(f"  [Tool Result] {observation}")

          messages.append(ai_message)
          messages.append(
               {
                    "role":"tool",
                    "content":str(observation)
               }
          ) # whatever result comes then we append that and when we run if checks
          # previous observations and based on that the current execution will happen
     print("ERROR: Max iterations reached without a final answer")
     return None


if __name__ == "__main__":
     print("Hello langchain agent (.bind_tools)")
     print()
     # result = run_Agent("What is the price of a laptop after adding gold discount?")
     result = run_Agent("after adding gold discount, What is the price of a laptop ?")
