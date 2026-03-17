# Indoor Navigation Web Application

ระบบนำทางภายในอาคารแบบ Web-based ที่รองรับการอัปโหลดวิดีโอเพื่อจำลองการเดิน และแสดงผลตำแหน่ง ทิศทาง และเส้นทางแบบ real-time บนแผนที่

## ฟีเจอร์

✅ อัปโหลดวิดีโอจำลองการเดิน (MP4, AVI, MOV)  
✅ เลือกต้นทางและปลายทางจาก dropdown  
✅ กำหนดช่วงเวลาในการดึงเฟรม (1-10 วินาที)  
✅ Localization แบบ real-time จากแต่ละเฟรม  
✅ แสดงผลบนแผนที่:
- 🔴 ตำแหน่งปัจจุบัน (กระพริบ)
- 🔵 ลูกศรทิศทางการหัน (camera orientation)
- 🟢 ลูกศรทิศทางที่ต้องเดิน (navigation direction)
- 🟣 เส้นทางการเดิน (path)

## การติดตั้ง

### 1. ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

### 2. ตรวจสอบไฟล์ที่จำเป็น

ตรวจสอบว่ามีไฟล์และโฟลเดอร์ต่อไปนี้:

```
web_navigate_test/
├── app.py                      # Flask backend server
├── localize_single.py          # Localization module
├── navigation.py               # Navigation module
├── build_topology.py           # Topology loader
├── json_map/
│   └── floor5.json            # Floor topology data
├── map/
│   └── floor5.jpg             # Floor plan image
├── static/
│   ├── index.html             # Web interface
│   ├── css/
│   │   └── style.css          # Styles
│   └── js/
│       └── main.js            # Frontend logic
├── uploads/                    # Video uploads (auto-created)
└── temp_frames/               # Temporary frames (auto-created)
```

**หมายเหตุ**: ต้องมีไฟล์ข้อมูลสำหรับ localization ที่ `localize_single.py` ต้องการ (เช่น `result_IMG_5003_2/` หรือตามที่กำหนดในโค้ด)

## การใช้งาน

### 1. เริ่ม Server

```bash
cd C:\Users\PC02\Desktop\Navigate\web_navigate_test
python app.py
```

คุณจะเห็นข้อความ:
```
🚀 Indoor Navigation Web Server
📍 Open browser: http://localhost:5000
```

### 2. เปิดเว็บบราวเซอร์

เปิด Chrome หรือ Firefox แล้วไปที่: `http://localhost:5000`

### 3. ใช้งานระบบ

1. **เลือกปลายทาง**: เลือกห้องที่ต้องการไปจาก dropdown "Destination"
2. **กำหนดช่วงเวลา**: ตั้งค่า Frame Interval (ค่าเริ่มต้น: 2 วินาที)
3. **อัปโหลดวิดีโอ**: ลากวิดีโอมาวางในกล่อง หรือคลิกเพื่อเลือกไฟล์
4. **เริ่มนำทาง**: กดปุ่ม "Start Navigation"
5. **ดูผลลัพธ์**: ระบบจะแสดงตำแหน่งและทิศทางแบบ real-time บนแผนที่

## วิธีการทำงาน

1. **Video Upload**: ผู้ใช้อัปโหลดวิดีโอที่บันทึกการเดินในอาคาร
2. **Frame Extraction**: ระบบดึงเฟรมจากวิดีโอทุกๆ N วินาที
3. **Localization**: แต่ละเฟรมจะถูกส่งไปยัง `localize_single.py` เพื่อหาตำแหน่ง (x, y) และทิศทาง (yaw)
4. **Path Planning**: ใช้ A* algorithm หาเส้นทางจากตำแหน่งปัจจุบันไปยังปลายทาง
5. **Real-time Visualization**: ส่งข้อมูลผ่าน Server-Sent Events (SSE) ไปยัง frontend เพื่อแสดงผลบนแผนที่

## Troubleshooting

### ปัญหา: Server ไม่สามารถเริ่มได้

- ตรวจสอบว่าติดตั้ง dependencies ครบถ้วน
- ตรวจสอบว่า port 5000 ไม่ถูกใช้งานโดยโปรแกรมอื่น

### ปัญหา: Localization ล้มเหลว

- ตรวจสอบว่ามีไฟล์ข้อมูล (keyframes, mappoints, etc.) ที่ `localize_single.py` ต้องการ
- ตรวจสอบ path ใน `localize_single.py` ว่าถูกต้อง

### ปัญหา: ไม่แสดงแผนที่

- ตรวจสอบว่ามีไฟล์ `map/floor5.jpg`
- ตรวจสอบ console ในเบราว์เซอร์ (F12) เพื่อดู error

### ปัญหา: ไม่มีห้องใน dropdown

- ตรวจสอบว่ามีไฟล์ `json_map/floor5.json`
- ตรวจสอบว่า JSON format ถูกต้อง

## เทคโนโลยีที่ใช้

- **Backend**: Flask (Python)
- **Frontend**: Vanilla HTML + CSS + JavaScript
- **Video Processing**: OpenCV
- **Localization**: Custom SLAM-based system
- **Navigation**: NetworkX (A* pathfinding)
- **Real-time Communication**: Server-Sent Events (SSE)

## UI Design

ใช้ **Modern Dark Theme** พร้อม:
- Glassmorphism effects
- Gradient backgrounds
- Smooth animations
- Responsive layout
- Premium color palette

ไม่ใช้ framework เพื่อความเร็วและความยืดหยุ่นในการปรับแต่ง
