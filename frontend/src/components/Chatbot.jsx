import React, { useState, useEffect, useRef } from 'react'
import { MessageSquare, Send, X, Bot, User } from 'lucide-react'

export default function Chatbot({ resultData, patientData }) {
  const [isOpen, setIsOpen] = useState(false)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const messagesEndRef = useRef(null)

  useEffect(() => {
    if (isOpen && messages.length === 0) {
      setMessages([
        {
          id: 1,
          sender: 'bot',
          text: `Hello! I'm the XAI Assistant. I can explain the AI's prediction of ${resultData?.prediction || 'Unknown'} or answer questions about the recommended diet plan.`
        }
      ])
    }
  }, [isOpen, resultData, messages.length])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const generateBotResponse = (userText) => {
    const text = userText.toLowerCase()
    
    // Simulate rule-based context-aware responses
    if (text.includes('why') || text.includes('reason') || text.includes('explain') || text.includes('factors')) {
      if (resultData?.important_features?.length > 0) {
        const topFeatures = resultData.important_features.map(f => f.feature).join(", ")
        return `The AI identified these top factors influencing the decision: ${topFeatures}. High impact values on these specific clinical metrics strongly swayed the prediction.`
      }
      return "I don't have SHAP feature data for this prediction to explain the exact factors."
    }
    
    if (text.includes('diet') || text.includes('food') || text.includes('eat') || text.includes('recommendation') || text.includes('lifestyle')) {
      if (resultData?.recommendations?.length > 0) {
        return `Based on the lab results, here are the recommendations:\n- ${resultData.recommendations.join('\n- ')}`
      }
      return "Maintain a healthy balanced diet. I don't see any critical out-of-range metrics requiring immediate drastic dietary changes."
    }
    
    if (text.includes('risk') || text.includes('probability')) {
      return `The predicted risk level is ${resultData?.risk_level} with a probability of ${(resultData?.probability * 100).toFixed(1)}%.`
    }
    
    return "I am a prototype assistant. Try asking me 'Why is the risk high?', 'What should they eat?', or 'What are the top factors?'"
  }

  const handleSend = (e) => {
    e.preventDefault()
    if (!input.trim()) return

    const newMsgs = [...messages, { id: Date.now(), sender: 'user', text: input }]
    setMessages(newMsgs)
    setInput('')

    // Simulate network delay
    setTimeout(() => {
      const reply = generateBotResponse(input)
      setMessages(prev => [...prev, { id: Date.now(), sender: 'bot', text: reply }])
    }, 600)
  }

  return (
    <>
      {!isOpen && (
        <button
          onClick={() => setIsOpen(true)}
          className="fixed bottom-6 right-6 bg-blue-600 hover:bg-blue-700 text-white p-4 rounded-full shadow-xl transition-transform hover:scale-110 print:hidden z-50 flex items-center gap-2"
        >
          <MessageSquare size={24} />
          <span className="font-bold hidden sm:inline">Ask AI Assistant</span>
        </button>
      )}

      {isOpen && (
        <div className="fixed bottom-6 right-6 w-96 h-[500px] bg-white rounded-xl shadow-2xl border border-slate-200 flex flex-col z-50 overflow-hidden print:hidden">
          {/* Header */}
          <div className="bg-blue-900 text-white p-4 flex justify-between items-center">
            <div className="flex items-center gap-2">
              <Bot size={20} />
              <h3 className="font-bold">XAI Clinical Assistant</h3>
            </div>
            <button onClick={() => setIsOpen(false)} className="text-blue-200 hover:text-white transition">
              <X size={20} />
            </button>
          </div>

          {/* Chat Area */}
          <div className="flex-1 overflow-y-auto p-4 bg-slate-50 space-y-4">
            {messages.map((msg) => (
              <div key={msg.id} className={`flex ${msg.sender === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div className={`flex gap-2 max-w-[85%] ${msg.sender === 'user' ? 'flex-row-reverse' : 'flex-row'}`}>
                  <div className={`w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 ${msg.sender === 'user' ? 'bg-slate-200 text-slate-600' : 'bg-blue-100 text-blue-600'}`}>
                    {msg.sender === 'user' ? <User size={16} /> : <Bot size={16} />}
                  </div>
                  <div className={`p-3 rounded-2xl text-sm whitespace-pre-wrap ${
                    msg.sender === 'user' 
                      ? 'bg-blue-600 text-white rounded-tr-none' 
                      : 'bg-white border border-slate-200 text-slate-700 rounded-tl-none shadow-sm'
                  }`}>
                    {msg.text}
                  </div>
                </div>
              </div>
            ))}
            <div ref={messagesEndRef} />
          </div>

          {/* Input Area */}
          <div className="p-4 bg-white border-t border-slate-200">
            <form onSubmit={handleSend} className="flex items-center gap-2">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about SHAP or diet..."
                className="flex-1 px-4 py-2 border border-slate-300 rounded-full focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 text-sm"
              />
              <button 
                type="submit" 
                disabled={!input.trim()}
                className="p-2 bg-blue-600 hover:bg-blue-700 text-white rounded-full transition disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <Send size={18} />
              </button>
            </form>
          </div>
        </div>
      )}
    </>
  )
}
