import React, { useState } from 'react'
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom'
import PatientForm from './components/PatientForm'
import Dashboard from './components/Dashboard'
import ImageUpload from './components/ImageUpload'
import Login from './components/Login'
import ProgressionTracker from './components/ProgressionTracker'
import { Activity, LayoutDashboard, FileText, Image as ImageIcon, LogOut, TrendingUp } from 'lucide-react'

function App() {
  const [isAuthenticated, setIsAuthenticated] = useState(false)
  const [doctorName, setDoctorName] = useState('')

  const handleLogin = (name) => {
    setIsAuthenticated(true)
    setDoctorName(name)
  }

  const handleLogout = () => {
    setIsAuthenticated(false)
    setDoctorName('')
  }

  if (!isAuthenticated) {
    return <Login onLogin={handleLogin} />
  }

  return (
    <Router>
      <div className="min-h-screen flex flex-col">
        <nav className="bg-blue-900 text-white p-4 shadow-md print:hidden">
          <div className="container mx-auto flex justify-between items-center">
            <Link to="/" className="text-xl font-bold flex items-center gap-2">
              <Activity />
              CKD AI Predictor
            </Link>
            <div className="flex items-center gap-6">
              <Link to="/" className="hover:text-blue-300 flex items-center gap-1">
                <FileText size={18}/> Predict
              </Link>
              <Link to="/ct-scan" className="hover:text-blue-300 flex items-center gap-1">
                <ImageIcon size={18}/> CT Scan
              </Link>
              <Link to="/progression" className="hover:text-blue-300 flex items-center gap-1">
                <TrendingUp size={18}/> Progression
              </Link>
              <Link to="/dashboard" className="hover:text-blue-300 flex items-center gap-1">
                <LayoutDashboard size={18}/> Dashboard
              </Link>
              
              <div className="border-l border-blue-700 pl-6 flex items-center gap-4">
                <span className="text-blue-200 text-sm">Welcome, {doctorName}</span>
                <button onClick={handleLogout} className="hover:text-red-300 flex items-center gap-1 text-sm font-semibold transition">
                  <LogOut size={16}/> Logout
                </button>
              </div>
            </div>
          </div>
        </nav>
        
        <main className="flex-grow container mx-auto p-4 py-8">
          <Routes>
            <Route path="/" element={<PatientForm />} />
            <Route path="/ct-scan" element={<ImageUpload />} />
            <Route path="/progression" element={<ProgressionTracker />} />
            <Route path="/dashboard" element={<Dashboard />} />
          </Routes>
        </main>
        
        <footer className="bg-slate-800 text-slate-300 text-center p-4 text-sm mt-auto print:hidden">
          <p>Explainable AI-Based Chronic Kidney Disease Risk Prediction System</p>
          <p className="mt-1 text-slate-400">Disclaimer: This application is a research prototype and is not a substitute for professional medical diagnosis.</p>
        </footer>
      </div>
    </Router>
  )
}

export default App
