from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

class ChatMessage(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)

class DatasetMetadata(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    source: str = Field(min_length=1)

    source_subset: str = Field(min_length=1)

    source_license: str | None = None

    source_id: str = Field(min_length=1)

    scenario_id: str = Field(min_length=1)

    arm: Literal["constructed", "annotated"] | None = None

    framework_code: str | None = None

    framework_name: str | None = None

    capability: str = Field(min_length=1)

    source_split: str = Field(min_length=1)

    review_status: Literal[
        "pending",
        "approved",
        "rejected",
        "needs_revision",
    ] = "pending"

class TrainingExample(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    id: str = Field(min_length=1)

    messages: list[ChatMessage] = Field(min_length=2)

    metadata: DatasetMetadata


    @model_validator(mode="after")
    def validate_conversation(self):

        roles = [message.role for message in self.messages]

        # A system message is optional, but only one is allowed,
        # and it must be the first message.
        if "system" in roles:

            if roles.count("system") > 1:
                raise ValueError(
                    "Only one system message is allowed."
                )

            if roles[0] != "system":
                raise ValueError(
                    "System message must appear first."
                )

            roles = roles[1:]

        if not roles:
            raise ValueError(
                "Conversation must contain user and assistant messages."
            )

        if roles[0] != "user":
            raise ValueError(
                "Conversation must begin with a user message."
            )

        if roles[-1] != "assistant":
            raise ValueError(
                "Conversation must end with an assistant response."
            )

        # Enforce strict user/assistant alternation.
        for index, role in enumerate(roles):

            expected = "user" if index % 2 == 0 else "assistant"

            if role != expected:
                raise ValueError(
                    f"Invalid message order at position {index}: "
                    f"expected '{expected}', got '{role}'."
                )

        return self
