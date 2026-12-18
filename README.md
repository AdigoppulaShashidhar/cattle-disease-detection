# 🏥 AI-Based Veterinary Decision Support System

> **Professional cattle disease detection and decision support system with ethical AI compliance**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18+-blue.svg)](https://reactjs.org/)
[![License](https://img.shields.io/badge/License-Academic-yellow.svg)]()

---

## 📋 Overview

An AI-powered **Veterinary Decision Support System (DSS)** that provides comprehensive disease detection and care guidance for cattle while maintaining strict ethical medical standards.

### ⚠️ Medical Disclaimer
**This system is a decision support tool only. It does NOT replace professional veterinary diagnosis and treatment. Always consult a licensed veterinarian.**

---

## ✨ Key Features

- ✅ **Cattle Validation** - Ensures only cattle images are processed
- ✅ **AI Disease Detection** - CNN-based classification with high accuracy
- ✅ **Risk Assessment** - Intelligent risk level determination (High/Medium/Low)
- ✅ **Care Guidance** - General, non-prescriptive care recommendations
- ✅ **Ethical Compliance** - No drug prescriptions, always recommends vet consultation
- ✅ **Modern Web Interface** - Professional, user-friendly React application
- ✅ **Secure Authentication** - JWT-based user authentication
- ✅ **History Tracking** - Save and review past diagnoses

---

## 🚀 Quick Start

### **Prerequisites**

- Python 3.8 or higher
- Node.js 16 or higher
- npm or yarn

### **Installation & Running**

#### **Option 1: One-Click Start (Windows)**

```bash
# Simply double-click
start_app.bat

# The application will:
# 1. Install all dependencies
# 2. Start backend server (http://localhost:8000)
# 3. Start frontend server (http://localhost:5173)
# 4. Open browser automatically
```

#### **Option 2: Manual Start**

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Start Backend
cd web_app/backend
python run_server.py
# Backend runs on http://localhost:8000

# 3. Start Frontend (new terminal)
cd web_app/frontend
npm install
npm run dev
# Frontend runs on http://localhost:5173
```

#### **Option 3: Command Line DSS**

```bash
# Analyze a single cattle image
python disease_detection.py --image path/to/cattle.jpg --save_report

# View comprehensive DSS report in terminal
```

---

## 📊 System Pipeline

```
User Upload → Cattle Validation → Disease Detection → Decision Support → Comprehensive Report
```

1. **Cattle Validation**: Verifies image contains cattle (rejects non-cattle images)
2. **Disease Detection**: AI-powered classification with confidence scoring
3. **Decision Support**: Risk assessment and care guidance generation
4. **Report Generation**: Structured output with mandatory disclaimer

---

## 🎯 Supported Diseases

| Disease | Description |
|---------|-------------|
| **Lumpy Skin Disease** | Viral disease with nodular skin lesions |
| **Foot and Mouth Disease** | Highly contagious viral disease |
| **Healthy** | No disease detected |

*Additional diseases can be added to `knowledge_base.json`*

---

## 🏗️ Project Structure

```
veterinary-dss/
├── web_app/
│   ├── backend/              # FastAPI backend
│   │   ├── main.py          # API with DSS integration
│   │   ├── models_db.py     # Database models
│   │   ├── schemas.py       # Pydantic schemas
│   │   └── database.py      # Database configuration
│   │
│   └── frontend/             # React frontend
│       ├── src/
│       │   ├── pages/       # React pages
│       │   ├── components/  # Reusable components
│       │   ├── context/     # Auth context
│       │   └── api/         # API client
│       └── package.json
│
├── Core DSS Modules/
│   ├── knowledge_base.json   # Disease information database
│   ├── decision_engine.py    # Decision support engine
│   ├── disease_detection.py  # Complete DSS pipeline
│   ├── cattle_validator.py   # Cattle image validation
│   ├── inference.py          # AI disease classification
│   ├── models.py             # Neural network architectures
│   └── config.py             # Configuration settings
│
├── models/                   # Trained AI models
├── docs/                     # Documentation
├── requirements.txt          # Python dependencies
├── start_app.bat            # One-click launcher
└── README.md                # This file
```

---

## 🔒 Ethical Constraints

### ✅ What the System DOES:
- Detect potential diseases using AI
- Provide confidence scores and risk assessment
- Offer general, non-prescriptive care guidance
- Recommend veterinary consultation

### ❌ What the System DOES NOT DO:
- ❌ Prescribe medications or dosages
- ❌ Replace veterinarians
- ❌ Make definitive diagnoses
- ❌ Provide treatment plans

---

## 🛠️ Technology Stack

### **Backend**
- **FastAPI** - Modern Python web framework
- **PyTorch** - Deep learning framework
- **SQLAlchemy** - ORM for database management
- **JWT** - Secure authentication

### **Frontend**
- **React 18+** - Modern UI library
- **TypeScript** - Type-safe JavaScript
- **Vite** - Fast build tool
- **Axios** - HTTP client

### **AI/ML**
- **EfficientNet** - CNN backbone for disease classification
- **YOLO** - Cattle detection and validation
- **Transfer Learning** - Pre-trained models fine-tuned

---

## 📖 API Documentation

Once the backend is running, visit:
- **Interactive API Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc

### **Key Endpoints**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/signup` | POST | Create user account |
| `/token` | POST | User login (returns JWT) |
| `/predict` | POST | Disease detection with DSS |
| `/history` | GET | Get diagnosis history |
| `/users/me` | GET | Get current user info |
| `/health` | GET | Health check |

---

## 🧪 Testing

### **Test the DSS Pipeline**

```bash
# Test with a cattle image
python disease_detection.py --image test_images/cattle.jpg

# Test cattle validation
python test_cattle_validation.py --image test_images/dog.jpg
# Should reject non-cattle images
```

### **Test Scenarios**

1. ✅ Valid cattle image with disease → Full DSS report
2. ✅ Valid cattle image (healthy) → Healthy status report
3. ✅ Non-cattle image → Rejection with error message
4. ✅ Low quality image → Lower confidence, appropriate risk level

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| **[DSS_ARCHITECTURE.md](docs/DSS_ARCHITECTURE.md)** | System architecture & design |
| **[DSS_QUICK_START.md](docs/DSS_QUICK_START.md)** | Quick start guide with examples |
| **[DSS_PROJECT_SUMMARY.md](docs/DSS_PROJECT_SUMMARY.md)** | Complete project overview |
| **[DSS_DIAGRAMS.md](docs/DSS_DIAGRAMS.md)** | Visual system diagrams |

---

## 🎓 Academic Use

This project is suitable for:
- ✅ Final year engineering project
- ✅ Research paper publication
- ✅ AI/ML portfolio demonstration
- ✅ Veterinary technology research
- ✅ Ethical AI case study

### **Skills Demonstrated**
- Machine Learning & Deep Learning
- Computer Vision
- Full-Stack Web Development
- RESTful API Design
- Database Management
- Authentication & Security
- Ethical AI Development
- Professional Documentation

---

## 🚨 Important Notes

### **System Purpose**
This system provides **preliminary assessment only**. It is NOT a substitute for professional veterinary diagnosis and treatment.

### **Always Consult a Veterinarian For:**
- Accurate diagnosis
- Treatment plans
- Medication prescriptions
- Emergency care

---

## 🔧 Configuration

### **Environment Variables**

Create a `.env` file in `web_app/backend/`:

```env
SECRET_KEY=your-secret-key-here-change-in-production
DATABASE_URL=sqlite:///./cattle_app.db
CORS_ORIGINS=http://localhost:5173,http://localhost:3000
```

### **Knowledge Base**

Customize disease information in `knowledge_base.json`:
- Disease descriptions
- Risk thresholds
- Care guidance
- Prevention measures

---

## 📈 Future Enhancements

- [ ] Mobile application (iOS/Android)
- [ ] Offline mode support
- [ ] Multi-language support
- [ ] More disease types
- [ ] Herd-level analytics
- [ ] Explainable AI (highlight affected areas)
- [ ] Integration with veterinary management systems

---

## 🤝 Contributing

This is an academic project. For suggestions or improvements:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## 📄 License

This project is developed for educational and research purposes. For commercial use, ensure compliance with local veterinary and medical device regulations.

---

## 🙏 Acknowledgments

- **PyTorch** - Deep learning framework
- **FastAPI** - Modern web framework
- **React** - Frontend library
- **Veterinary Community** - Domain knowledge and guidance

---

## 📧 Support

For questions or issues:
- Check the [documentation](docs/)
- Review the [Quick Start Guide](docs/DSS_QUICK_START.md)
- Consult the [API Documentation](http://localhost:8000/docs)

---

<div align="center">

**Made with ❤️ for Animal Welfare**

[![Status](https://img.shields.io/badge/Status-Production--Ready-success)]()
[![Ethical AI](https://img.shields.io/badge/Ethical-AI-blue)]()
[![Documentation](https://img.shields.io/badge/Documentation-Complete-green)]()

**Transform cattle health monitoring with AI-powered decision support! 🐄🏥**

</div>

---

**Version**: 2.0.0  
**Last Updated**: January 2026  
**Status**: Production-Ready ✅
