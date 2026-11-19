from pydantic import BaseModel, ConfigDict, Field

from app.models.tool_execution import RagAskExecution


class AskObservation(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    subquestion: str = Field(min_length=1)
    question: str = Field(min_length=1)
    execution: RagAskExecution