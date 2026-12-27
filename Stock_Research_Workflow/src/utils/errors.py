"""Expected provider and LLM exception types handled at integration boundaries."""

from curl_cffi.requests.exceptions import RequestException as CurlRequestException
from openai import OpenAIError
from requests.exceptions import RequestException as RequestsRequestException
from yfinance.exceptions import YFException

PROVIDER_ERRORS = (
    CurlRequestException,
    RequestsRequestException,
    YFException,
    TimeoutError,
    ConnectionError,
)

LLM_ERRORS = (OpenAIError, TimeoutError, ConnectionError)

APP_ERRORS = LLM_ERRORS + PROVIDER_ERRORS
