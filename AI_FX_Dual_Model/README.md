# AI_FX_Dual_Model｜AI 外匯決策輔助系統

結合匯率數值預測、漲跌方向分類、模型可靠度檢查與個人化換匯策略的 Flask 網頁專案。

## 功能
- TWD 對 USD、JPY、EUR 參考匯率資料
- Frankfurter API v2 匯率資料同步
- 匯率歷史走勢與 CSV 匯出
- Regression 數值預測 + Classification 漲跌方向分類
- 5 / 20 個交易日預測區間
- 立即換匯、等待目標匯率、分批換匯策略比較
- 依保守／中性／積極風險偏好產生策略建議
- 歷史情境回測與模型評估

## 本機執行
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```
開啟 http://127.0.0.1:5000

## Render 公開部署
1. 將此資料夾中的完整內容上傳至 GitHub Repository。
2. 登入 https://render.com ，選擇 **New + → Blueprint**。
3. 連接 GitHub 並選取本 Repository。
4. Render 會讀取 `render.yaml`，依設定安裝套件並以 Gunicorn 啟動 Flask。
5. 部署完成後，在 Render 服務頁面取得 `https://<服務名稱>.onrender.com` 公開網址。

## 注意事項
- 匯率為 Frankfurter API v2 參考匯率，不等於銀行實際買賣價。
- 未完整納入銀行價差、所有費用與交易限制。
- 預測及歷史回測不代表未來績效，僅供教育、研究及決策輔助，不構成金融建議。
- Render 免費 Web Service 的本機檔案系統可能在重新部署／重啟時重置；本專案 SQLite 資料庫 `fx_advisor.db` 儲存在本機檔案系統，因此線上同步資料與歷史紀錄可能被清除。若要長期保存，應改接 PostgreSQL 或具持久化儲存的方案。
- 免費服務可能閒置休眠，首次訪問需要等待啟動。
