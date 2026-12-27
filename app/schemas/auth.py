from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class Token(BaseModel):
    """Schema for JWT access token response."""

    access_token: str = Field(..., description="Encoded JWT Bearer access token")
    token_type: str = Field("bearer", description="Token type")


class TokenData(BaseModel):
    """Internal decoded JWT token payload."""

    username: str | None = None
    role: str | None = None


class UserCreate(BaseModel):
    """Schema for creating a new user."""

    username: str = Field(..., min_length=3, max_length=64, description="Unique username")
    email: EmailStr = Field(..., description="Valid email address")
    password: str = Field(..., min_length=6, max_length=128, description="User password")
    role: str = Field("user", description="User role ('user' or 'admin')")


class UserResponse(BaseModel):
    """Public user profile schema."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    role: str
    is_active: bool
    created_at: datetime


class LoginRequest(BaseModel):
    """Schema for username/password login."""

    username: str = Field(..., min_length=1, description="Username")
    password: str = Field(..., min_length=1, description="Password")
