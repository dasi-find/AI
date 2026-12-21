"""수색카드 등록 전 텍스트 전처리. 사진 URL은 읽거나 저장하지 않는다."""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta, timezone
from typing import Annotated, Literal

from fastapi import APIRouter
from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

router = APIRouter()
ANALYSIS_PATH = "/internal/v1/search-card-analyses"
KST = timezone(timedelta(hours=9))


def _java_length(text: str) -> int:
    # BE의 @Size와 String.length()는 UTF-16 코드 단위로 길이를 센다.
    return len(text.encode("utf-16-le")) // 2


def _limit(units: int) -> AfterValidator:
    def validate(text: str) -> str:
        if _java_length(text) > units:
            raise ValueError("문자열이 허용 길이를 넘었습니다.")
        return text

    return AfterValidator(validate)


RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Attribute = Annotated[RequiredText, _limit(50)]
Name = Annotated[RequiredText, _limit(100)]


class ImageReference(BaseModel):
    imageId: int = Field(strict=True, gt=0)
    imageUrl: AnyHttpUrl = Field(repr=False, exclude=True)
    imageType: Literal["ACTUAL", "REFERENCE"]


class LostLocation(BaseModel):
    placeName: Name
    address: Annotated[RequiredText, _limit(255)]
    latitude: float = Field(strict=True, ge=-90, le=90)
    longitude: float = Field(strict=True, ge=-180, le=180)
    description: Annotated[str, _limit(1000)] | None = None


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Attribute
    itemName: Name
    colors: list[Attribute] = Field(max_length=10)
    brand: Annotated[str, _limit(100)] | None = None
    featureDescription: Annotated[RequiredText, _limit(2000)]
    images: list[ImageReference] = Field(max_length=5)
    lostDate: date
    lostStartTime: time | None = None
    lostEndTime: time | None = None
    lostLocation: LostLocation

    @field_validator("lostDate", mode="before")
    @classmethod
    def local_date(cls, value: object) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("분실 날짜 형식이 올바르지 않습니다.")
        return value

    @field_validator("lostStartTime", "lostEndTime", mode="before")
    @classmethod
    def local_time(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not re.fullmatch(r"\d{2}:\d{2}(:\d{2}(\.\d{1,9})?)?", value):
            raise ValueError("시간 형식이 올바르지 않습니다.")
        return value

    @model_validator(mode="after")
    def validate_card(self) -> AnalysisRequest:
        if len({image.imageId for image in self.images}) != len(self.images):
            raise ValueError("중복된 사진입니다.")
        if self.lostDate > datetime.now(KST).date():
            raise ValueError("분실 날짜는 미래일 수 없습니다.")
        if self.lostStartTime and self.lostEndTime and self.lostStartTime > self.lostEndTime:
            raise ValueError("분실 시간 범위가 올바르지 않습니다.")
        return self


class AnalysisResult(BaseModel):
    category: Attribute
    itemName: Name
    colors: list[Attribute] = Field(max_length=10)
    brand: Name | None
    materials: list[Attribute] = Field(max_length=10)
    ocrText: str | None = None
    features: list[Annotated[str, StringConstraints(min_length=1), _limit(500)]] = Field(max_length=20)
    modelVersion: str = "text-rules-v1"


_MATERIAL = re.compile(
    r"(?:인조\s*가죽|천연\s*가죽|합성\s*가죽|소가죽|가죽|실리콘|플라스틱|"
    r"스테인리스|알루미늄|금속|나일론|캔버스|데님|폴리에스터|고무)"
    r"(?=$|[\s·/()\-]|소재|재질|으로|로|지갑|가방|케이스|파우치|제품|입니다|이에요|예요)"
)
_UNCERTAIN = re.compile(r"아니|아닌|아님|말고|모르|불확실|같[아은]|없|느낌|무늬|추정|\?")


def _materials(name: str, description: str) -> list[str]:
    # 재질을 추측하지 않고 직접 명시한 단어만 수정 가능한 제안으로 보낸다.
    found: dict[str, None] = {}
    for phrase in re.split(r"[,，.\n]", f"{name}\n{description}"):
        if not _UNCERTAIN.search(phrase):
            for match in _MATERIAL.finditer(phrase):
                found["".join(match.group().split())] = None
    return list(found)[:10]


def _features(description: str) -> list[str]:
    """공백만 있는 조각 없이, 이모지와 긴 원문도 BE 저장 한도에 맞춘다."""
    # 한 조각 전체를 채울 만큼 긴 연속 공백만 축약한다. 일반적인 경계 공백은 보존한다.
    description = re.sub(r"\s{499,}", " ", description)
    features = []
    start = units = 0
    for index, char in enumerate(description):
        width = 2 if ord(char) > 0xFFFF else 1
        if units + width > 500:
            features.append(description[start:index])
            start, units = index, 0
        units += width
    features.append(description[start:])
    return features


@router.post(ANALYSIS_PATH)
def analyze_card(card: AnalysisRequest) -> AnalysisResult:
    return AnalysisResult(
        category=card.category,
        itemName=card.itemName,
        colors=list(dict.fromkeys(card.colors)),
        brand=(card.brand or "").strip() or None,
        materials=_materials(card.itemName, card.featureDescription),
        features=_features(card.featureDescription),
    )
