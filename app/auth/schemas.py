import uuid
from pydantic import BaseModel, EmailStr, Field, field_validator

class UserBase(BaseModel):
    email: EmailStr
    display_name: str = Field(default="", max_length=100)


class UserCreate(UserBase):
    password: str = Field(min_length=8, max_length=72)


class UserResponse(UserBase):
    id: uuid.UUID
    is_active: bool
    vault_salt: str = ""

    model_config = {
        "from_attributes": True
    }


class Token(BaseModel):
    access_token: str
    token_type: str
    vault_salt: str = ""
    user: UserResponse | None = None


class TokenData(BaseModel):
    user_id: str | None = None


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class _OTPCodeMixin(BaseModel):
    email: EmailStr
    otp: str = Field(min_length=6, max_length=6, pattern=r"^[0-9]{6}$")

    @field_validator("otp", mode="before")
    @classmethod
    def _strip_otp(cls, value: object) -> object:
        """Trim accidental surrounding whitespace on pasted 6-digit verification codes."""
        if isinstance(value, str):
            return value.strip()
        return value


class VerifyOTPRequest(_OTPCodeMixin):
    pass


class ResetPasswordRequest(_OTPCodeMixin):
    new_password: str = Field(min_length=8, max_length=72)


class MessageResponse(BaseModel):
    message: str
