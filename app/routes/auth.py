from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.auth.security import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.db.models import User
from app.db.session import get_db
from app.schemas.auth import LoginRequest, Token, UserCreate, UserResponse

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
    description="Creates a new user with Argon2id-hashed credentials.",
    responses={
        201: {"description": "User created successfully"},
        400: {"description": "Username or email already registered"},
    },
)
def register_user(user_in: UserCreate, db: Session = Depends(get_db)) -> UserResponse:
    """Register a new user with hashed password."""
    stmt = select(User).where(or_(User.username == user_in.username, User.email == user_in.email))
    existing_user = db.scalar(stmt)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username or email is already registered",
        )

    user = User(
        username=user_in.username,
        email=user_in.email,
        hashed_password=hash_password(user_in.password),
        role=user_in.role if user_in.role in ["user", "admin"] else "user",
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return UserResponse.model_validate(user)


@router.post(
    "/login",
    response_model=Token,
    summary="OAuth2 login to obtain JWT Bearer token",
    description="Authenticates credentials using Argon2id and issues a signed PyJWT token.",
    responses={
        200: {"description": "Successful authentication with JWT token"},
        401: {"description": "Invalid credentials or inactive user account"},
    },
)
def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
) -> Token:
    """Standard OAuth2 form login endpoint compatible with Swagger UI."""
    stmt = select(User).where(User.username == form_data.username)
    user = db.scalar(stmt)

    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(data={"sub": user.username, "role": user.role})
    return Token(access_token=token, token_type="bearer")


@router.post(
    "/token",
    response_model=Token,
    summary="JSON login to obtain JWT Bearer token",
    description="Authenticates via JSON payload and returns a signed PyJWT token.",
)
def login_json(
    credentials: LoginRequest,
    db: Session = Depends(get_db),
) -> Token:
    """Alternative JSON body login endpoint."""
    stmt = select(User).where(User.username == credentials.username)
    user = db.scalar(stmt)

    if not user or not verify_password(credentials.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(data={"sub": user.username, "role": user.role})
    return Token(access_token=token, token_type="bearer")


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get current user profile",
    description="Retrieves the profile of the currently authenticated user.",
)
def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return authenticated user profile."""
    return UserResponse.model_validate(current_user)
