import React, { useState, useEffect } from 'react'
import axios from 'axios'
import { Activity, Clock, BarChart2 } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, ResponsiveContainer, PieChart, Pie, Cell } from 'recharts'

export default function Dashboard() {
  const [history, setHistory] = useState([])
  const [modelInfo, setModelInfo] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [histRes, modelRes] = await Promise.all([
          axios.get('http://localhost:8000/api/predictions'),
          axios.get('http://localhost:8000/api/model-info')
        ])
        setHistory(histRes.data)
        setModelInfo(modelRes.data)
      } catch (err) {
        console.error("Failed to fetch dashboard data", err)
      } finally {
        setLoading(false)
      }
    }
    fetchData()
  }, [])

  const ckdCount = history.filter(h => h.prediction === 'CKD').length
  const notCkdCount = history.length - ckdCount

  const pieData = [
    { name: 'CKD (High Risk)', value: ckdCount },
    { name: 'Not CKD (Low Risk)', value: notCkdCount }
  ]
  const COLORS = ['#ef4444', '#22c55e']

  return (
    <div className="max-w-6xl mx-auto">
      <h2 className="text-2xl font-bold mb-6 text-slate-800 border-b pb-2">Prediction Dashboard</h2>
      
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
        <div className="bg-white p-6 rounded-lg shadow border border-slate-200">
          <h3 className="text-sm font-semibold text-slate-500 uppercase">Total Predictions</h3>
          <p className="text-3xl font-bold text-blue-600 mt-2">{history.length}</p>
        </div>
        <div className="bg-white p-6 rounded-lg shadow border border-slate-200">
          <h3 className="text-sm font-semibold text-slate-500 uppercase">High Risk (CKD)</h3>
          <p className="text-3xl font-bold text-red-600 mt-2">{ckdCount}</p>
        </div>
        <div className="bg-white p-6 rounded-lg shadow border border-slate-200">
          <h3 className="text-sm font-semibold text-slate-500 uppercase">Model Used</h3>
          <p className="text-xl font-bold text-slate-700 mt-2">
            {history.length > 0 ? history[0].model_name : 'N/A'}
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
        <div className="bg-white rounded-lg shadow border border-slate-200 p-6">
          <div className="flex items-center gap-2 mb-4">
            <BarChart2 size={18} className="text-slate-500"/>
            <h3 className="font-semibold text-slate-700">Model Performance Comparison</h3>
          </div>
          <div className="h-72 w-full">
            {modelInfo.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={modelInfo} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="Model" />
                  <YAxis domain={[0, 1]} />
                  <RechartsTooltip />
                  <Legend />
                  <Bar dataKey="Accuracy" fill="#3b82f6" name="Accuracy" />
                  <Bar dataKey="F1" fill="#8b5cf6" name="F1-Score" />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-slate-400">No model data available</div>
            )}
          </div>
        </div>
        
        <div className="bg-white rounded-lg shadow border border-slate-200 p-6">
          <div className="flex items-center gap-2 mb-4">
            <Activity size={18} className="text-slate-500"/>
            <h3 className="font-semibold text-slate-700">Prediction Distribution</h3>
          </div>
          <div className="h-72 w-full">
            {history.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={90}
                    fill="#8884d8"
                    paddingAngle={5}
                    dataKey="value"
                    label={({name, percent}) => `${name} ${(percent * 100).toFixed(0)}%`}
                  >
                    {pieData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                    ))}
                  </Pie>
                  <RechartsTooltip />
                </PieChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-slate-400">No predictions yet</div>
            )}
          </div>
        </div>
      </div>

      <div className="bg-white rounded-lg shadow border border-slate-200 overflow-hidden">
        <div className="p-4 bg-slate-50 border-b flex items-center gap-2">
          <Clock size={18} className="text-slate-500"/>
          <h3 className="font-semibold text-slate-700">Recent Prediction History</h3>
        </div>
        
        {loading ? (
          <div className="p-8 text-center text-slate-500"><Activity className="animate-spin inline mr-2"/> Loading data...</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-100 text-slate-600">
                <tr>
                  <th className="p-4 font-semibold">ID</th>
                  <th className="p-4 font-semibold">Date</th>
                  <th className="p-4 font-semibold">Age</th>
                  <th className="p-4 font-semibold">Prediction</th>
                  <th className="p-4 font-semibold">Probability</th>
                  <th className="p-4 font-semibold">Risk Level</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {history.map((record) => (
                  <tr key={record.id} className="hover:bg-slate-50">
                    <td className="p-4 text-slate-500">#{record.id}</td>
                    <td className="p-4">{new Date(record.created_at).toLocaleString()}</td>
                    <td className="p-4">{record.age}</td>
                    <td className="p-4">
                      <span className={`px-2 py-1 rounded text-xs font-bold ${record.prediction === 'CKD' ? 'bg-red-100 text-red-800' : 'bg-green-100 text-green-800'}`}>
                        {record.prediction}
                      </span>
                    </td>
                    <td className="p-4">{(record.probability * 100).toFixed(1)}%</td>
                    <td className="p-4">{record.risk_level}</td>
                  </tr>
                ))}
                {history.length === 0 && (
                  <tr>
                    <td colSpan="6" className="p-8 text-center text-slate-500">No predictions recorded yet.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
