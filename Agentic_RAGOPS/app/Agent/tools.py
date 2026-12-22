from langchain_community.tools.tavily_search import TavilySearchResults
from config.config import TAVILY_API_KEY

class Fallbackstools:
    
    def __init__(self):
        self.tavily_search = (TavilySearchResults(max_result =5)
                              if TAVILY_API_KEY else None)
        
    def financial_calculator(self,
        calculation_type,
        monthly_investment=None,
        years=None,
        annual_return=None,
        principal=None):

        if calculation_type == "sip":
            missing = []
            if monthly_investment is None:
                missing.append("monthly investment amount")
            if years is None:
                missing.append("investment period in years")
            if annual_return is None:
                missing.append("expected annual return percentage")
            if missing:
                return "Please provide: " + ", ".join(missing) + "."

            months = int(years * 12)
            monthly_rate = annual_return / 100 / 12

            if monthly_rate == 0:
                maturity_value = monthly_investment * months
            else:
                maturity_value = monthly_investment * (((1 + monthly_rate) ** months - 1)/ monthly_rate)

            invested_amount = monthly_investment * months

            return (
                f"SIP maturity value: ₹{maturity_value:,.2f}\n"
                f"Total invested: ₹{invested_amount:,.2f}\n"
                f"Estimated returns: ₹{maturity_value - invested_amount:,.2f}\n"
                "Assumption: investment is made at the end of each month."
            )

        elif calculation_type == "compound_interest":
            missing = []
            if principal is None:
                missing.append("principal amount")
            if years is None:
                missing.append("time period in years")
            if annual_return is None:
                missing.append("annual interest rate percentage")
            if missing:
                return "Please provide: " + ", ".join(missing) + "."

            maturity_value = principal * (1 + annual_return / 100) ** years
            interest = maturity_value - principal

            return (
                f"Final amount: ₹{maturity_value:,.2f}\n"
                f"Principal: ₹{principal:,.2f}\n"
                f"Compound interest earned: ₹{interest:,.2f}\n"
                "Assumption: interest is compounded annually."
            )

        return ("Calculation type is not supported. ")

    def internet_search(self, query):

        if self.tavily_search is None:
            return ( "Internet search is unavailable. Please configure TAVILY_API_KEY.")

        results = self.tavily_search.invoke({"query": query})
        formatted_results = []

        for item in results:

            title = item.get("title", "Untitled")
            content = item.get("content", "")
            url = item.get("url", "")

            formatted_results.append(
                f"Title: {title}\n"
                f"Content: {content}\n"
                f"Source URL: {url}"
            )

        return "\n\n".join(formatted_results)