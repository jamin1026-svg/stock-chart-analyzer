# 주식 차트 분석기 (차트/지표)



## 실행 (Streamlit 웹 앱)



PowerShell에서 프로젝트 폴더로 이동 후:



```bash

python -m pip install -r requirements.txt

python -m streamlit run app.py

```



실행하면 브라우저가 열리고, 입력창에 **티커**(예: `AAPL`, `TSLA`, `005930.KS`)를 넣고 `분석하기`를 누르면

캔들차트와 지표(SMA/EMA/RSI/MACD)가 표시됩니다.

**관심종목:** 왼쪽 사이드바(또는 **⭐ 관심종목 추가** 버튼)에서 종목을 모아 두면 `watchlist.json`에 저장되며, 목록에서 **열기**·**분석**으로 바로 불러올 수 있습니다.

**매수 시그널 스크리너:** 사이드바 **「매수 시그널 스크리너」** 에서 스캔 후 **국내·해외 각각 시그널 점수 상위 30개**(기본)만 표시합니다.

```bash
# 콘솔 (예: 코스피 상위 100개만)
python screener.py --markets KOSPI,KOSDAQ,NASDAQ --limit 100
```



## 콘솔 버전(선택)



```bash

python main.py

```


