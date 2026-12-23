use crate::error::{LocusError, Result};
use crate::sql::ast::*;
use crate::sql::lexer::{lex, Token, TokenKind};
use crate::types::{FilterExpr, MetadataValue, Metric, QuantizationMode};

pub fn parse_sql(input: &str) -> Result<Statement> {
    let tokens = lex(input)?;
    let mut p = Parser { tokens, pos: 0 };
    let stmt = p.parse_statement()?;
    p.expect_eof()?;
    Ok(stmt)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }
    fn bump(&mut self) -> Token {
        let t = self.tokens[self.pos].clone();
        if !matches!(t.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        t
    }
    fn err<T>(&self, msg: impl Into<String>) -> Result<T> {
        let t = self.peek();
        Err(LocusError::InvalidConfig(format!(
            "{} at {}:{}",
            msg.into(),
            t.line,
            t.col
        )))
    }
    fn expect_eof(&self) -> Result<()> {
        match &self.peek().kind {
            TokenKind::Eof => Ok(()),
            _ => self.err("unexpected trailing tokens"),
        }
    }
    fn eat_ident_upper(&mut self, kw: &str) -> bool {
        if let TokenKind::Ident(s) = &self.peek().kind {
            if s.eq_ignore_ascii_case(kw) {
                self.bump();
                return true;
            }
        }
        false
    }
    fn expect_ident_upper(&mut self, kw: &str) -> Result<()> {
        if self.eat_ident_upper(kw) {
            Ok(())
        } else {
            self.err(format!("expected {}", kw))
        }
    }
    fn expect_ident_any(&mut self) -> Result<String> {
        match &self.peek().kind.clone() {
            TokenKind::Ident(s) => {
                let s = s.clone();
                self.bump();
                Ok(s)
            }
            _ => self.err("expected identifier"),
        }
    }
    fn expect_string(&mut self) -> Result<String> {
        match &self.peek().kind.clone() {
            TokenKind::String(s) => {
                let s = s.clone();
                self.bump();
                Ok(s)
            }
            _ => self.err("expected string literal"),
        }
    }
    fn expect_int_usize(&mut self) -> Result<usize> {
        match &self.peek().kind {
            TokenKind::Int(v) if *v >= 0 => {
                let v = *v as usize;
                self.bump();
                Ok(v)
            }
            _ => self.err("expected non-negative integer"),
        }
    }
    fn expect_int_u64(&mut self) -> Result<u64> {
        match &self.peek().kind {
            TokenKind::Int(v) if *v >= 0 => {
                let v = *v as u64;
                self.bump();
                Ok(v)
            }
            _ => self.err("expected non-negative integer id"),
        }
    }
    fn expect_punct(&mut self, kind: &TokenKind, name: &str) -> Result<()> {
        if std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(kind) {
            // also check exact for ops/paren kinds that have no payload
            match (&self.peek().kind, kind) {
                (TokenKind::LParen, TokenKind::LParen)
                | (TokenKind::RParen, TokenKind::RParen)
                | (TokenKind::Comma, TokenKind::Comma)
                | (TokenKind::Star, TokenKind::Star)
                | (TokenKind::Eq, TokenKind::Eq)
                | (TokenKind::Neq, TokenKind::Neq)
                | (TokenKind::Gt, TokenKind::Gt)
                | (TokenKind::Gte, TokenKind::Gte)
                | (TokenKind::Lt, TokenKind::Lt)
                | (TokenKind::Lte, TokenKind::Lte)
                | (TokenKind::LBracket, TokenKind::LBracket)
                | (TokenKind::RBracket, TokenKind::RBracket)
                | (TokenKind::L2Op, TokenKind::L2Op)
                | (TokenKind::CosineOp, TokenKind::CosineOp)
                | (TokenKind::DotOp, TokenKind::DotOp) => {
                    self.bump();
                    Ok(())
                }
                _ => self.err(format!("expected {}", name)),
            }
        } else {
            self.err(format!("expected {}", name))
        }
    }

    fn parse_statement(&mut self) -> Result<Statement> {
        if self.eat_ident_upper("SHOW") {
            self.expect_ident_upper("COLLECTIONS")?;
            return Ok(Statement::ShowCollections);
        }
        if self.eat_ident_upper("CREATE") {
            self.expect_ident_upper("COLLECTION")?;
            let name = self.expect_ident_any()?;
            self.expect_punct(&TokenKind::LParen, "(")?;
            // DIM <usize>
            self.expect_ident_upper("DIM")?;
            let dimension = self.expect_int_usize()?;
            self.expect_punct(&TokenKind::Comma, ",")?;
            self.expect_ident_upper("METRIC")?;
            let metric_s = self.expect_string()?;
            self.expect_punct(&TokenKind::Comma, ",")?;
            self.expect_ident_upper("QUANTIZATION")?;
            let quant_s = self.expect_string()?;
            self.expect_punct(&TokenKind::RParen, ")")?;
            let metric = parse_metric(&metric_s).ok_or_else(|| {
                LocusError::InvalidConfig(format!(
                    "unknown metric '{}' at {}:{}",
                    metric_s,
                    self.peek().line,
                    self.peek().col
                ))
            })?;
            let quantization = parse_quant(&quant_s).ok_or_else(|| {
                LocusError::InvalidConfig(format!(
                    "unknown quantization '{}' at {}:{}",
                    quant_s,
                    self.peek().line,
                    self.peek().col
                ))
            })?;
            return Ok(Statement::CreateCollection(CreateCollectionStmt {
                name,
                dimension,
                metric,
                quantization,
            }));
        }
        if self.eat_ident_upper("DROP") {
            self.expect_ident_upper("COLLECTION")?;
            let name = self.expect_ident_any()?;
            return Ok(Statement::DropCollection { name });
        }
        if self.eat_ident_upper("DELETE") {
            self.expect_ident_upper("FROM")?;
            let collection = self.expect_ident_any()?;
            self.expect_ident_upper("WHERE")?;
            // expect id = <u64>
            let field = self.expect_ident_any()?;
            if !field.eq_ignore_ascii_case("id") {
                return self.err("DELETE only supports WHERE id = <u64>");
            }
            self.expect_punct(&TokenKind::Eq, "=")?;
            let id = self.expect_int_u64()?;
            return Ok(Statement::Delete { collection, id });
        }
        if self.eat_ident_upper("SELECT") {
            return self.parse_select();
        }
        self.err("expected SHOW, CREATE, DROP, DELETE, or SELECT")
    }

    fn parse_select(&mut self) -> Result<Statement> {
        let columns = self.parse_select_items()?;
        self.expect_ident_upper("FROM")?;
        let collection = self.expect_ident_any()?;

        let mut where_expr = None;
        let mut order_by = None;
        let mut fusion = None;
        let mut limit = None;
        let mut ef_search = None;

        // optional clauses in flexible order, but we parse in common order with loops
        loop {
            if self.eat_ident_upper("WHERE") {
                if where_expr.is_some() {
                    return self.err("duplicate WHERE");
                }
                where_expr = Some(self.parse_or_expr()?);
                continue;
            }
            if self.eat_ident_upper("ORDER") {
                if order_by.is_some() {
                    return self.err("duplicate ORDER BY");
                }
                self.expect_ident_upper("BY")?;
                // either vector <op> [...] or BM25('...')
                if let TokenKind::Ident(s) = &self.peek().kind.clone() {
                    if s.eq_ignore_ascii_case("VECTOR") {
                        self.bump();
                        let op = self.parse_vector_op()?;
                        let vector = self.parse_vector_literal()?;
                        order_by = Some(OrderBy::Vector { op, vector });
                        continue;
                    } else if s.eq_ignore_ascii_case("BM25") {
                        self.bump();
                        self.expect_punct(&TokenKind::LParen, "(")?;
                        let q = self.expect_string()?;
                        self.expect_punct(&TokenKind::RParen, ")")?;
                        order_by = Some(OrderBy::Bm25 { query: q });
                        continue;
                    }
                }
                return self.err("expected ORDER BY vector <op> [...] or BM25('query')");
            }
            if self.eat_ident_upper("USING") {
                if fusion.is_some() {
                    return self.err("duplicate USING");
                }
                if self.eat_ident_upper("RRF") {
                    self.expect_punct(&TokenKind::LParen, "(")?;
                    // k=60 or just 60
                    let mut k = 60usize;
                    if self.eat_ident_upper("K") {
                        self.expect_punct(&TokenKind::Eq, "=")?;
                        k = self.expect_int_usize()?;
                    } else if matches!(self.peek().kind, TokenKind::Int(_)) {
                        k = self.expect_int_usize()?;
                    }
                    self.expect_punct(&TokenKind::RParen, ")")?;
                    fusion = Some(FusionSpec::Rrf { k });
                    continue;
                } else if self.eat_ident_upper("LINEAR") {
                    self.expect_punct(&TokenKind::LParen, "(")?;
                    let alpha = if self.eat_ident_upper("ALPHA") {
                        self.expect_punct(&TokenKind::Eq, "=")?;
                        self.expect_number_f32()?
                    } else {
                        self.expect_number_f32()?
                    };
                    self.expect_punct(&TokenKind::RParen, ")")?;
                    if !(0.0..=1.0).contains(&alpha) {
                        return self.err("LINEAR alpha must be in [0.0, 1.0]");
                    }
                    fusion = Some(FusionSpec::Linear { alpha });
                    continue;
                } else {
                    return self.err("expected USING RRF(...) or USING LINEAR(...)");
                }
            }
            if self.eat_ident_upper("LIMIT") {
                if limit.is_some() {
                    return self.err("duplicate LIMIT");
                }
                limit = Some(self.expect_int_usize()?);
                continue;
            }
            if self.eat_ident_upper("EF_SEARCH") {
                if ef_search.is_some() {
                    return self.err("duplicate EF_SEARCH");
                }
                ef_search = Some(self.expect_int_usize()?);
                continue;
            }
            break;
        }

        Ok(Statement::Select(SelectStmt {
            columns,
            collection,
            where_expr,
            order_by,
            fusion,
            limit,
            ef_search,
        }))
    }

    fn parse_select_items(&mut self) -> Result<Vec<SelectItem>> {
        let mut items = Vec::new();
        loop {
            if matches!(self.peek().kind, TokenKind::Star) {
                self.bump();
                items.push(SelectItem::Star);
            } else {
                let col = self.expect_ident_any()?;
                items.push(SelectItem::Column(col));
            }
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
                continue;
            }
            break;
        }
        Ok(items)
    }

    fn parse_vector_op(&mut self) -> Result<VectorOp> {
        let t = self.bump();
        match t.kind {
            TokenKind::L2Op => Ok(VectorOp::L2),
            TokenKind::CosineOp => Ok(VectorOp::Cosine),
            TokenKind::DotOp => Ok(VectorOp::Dot),
            _ => Err(LocusError::InvalidConfig(format!(
                "expected vector operator (<->, <=>, <#>) at {}:{}",
                t.line, t.col
            ))),
        }
    }

    fn parse_vector_literal(&mut self) -> Result<Vec<f32>> {
        self.expect_punct(&TokenKind::LBracket, "[")?;
        let mut vals = Vec::new();
        if matches!(self.peek().kind, TokenKind::RBracket) {
            self.bump();
            return Ok(vals);
        }
        loop {
            vals.push(self.expect_number_f32()?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
                continue;
            }
            break;
        }
        self.expect_punct(&TokenKind::RBracket, "]")?;
        Ok(vals)
    }

    fn expect_number_f32(&mut self) -> Result<f32> {
        match &self.peek().kind.clone() {
            TokenKind::Int(v) => {
                let v = *v as f32;
                self.bump();
                Ok(v)
            }
            TokenKind::Float(v) => {
                let v = *v as f32;
                self.bump();
                Ok(v)
            }
            _ => self.err("expected numeric literal"),
        }
    }

    // --- WHERE expression parsing (AND > OR precedence) ---
    fn parse_or_expr(&mut self) -> Result<FilterExpr> {
        let mut left = self.parse_and_expr()?;
        while self.eat_ident_upper("OR") {
            let right = self.parse_and_expr()?;
            left = FilterExpr::Or(vec![left, right]);
        }
        Ok(left)
    }
    fn parse_and_expr(&mut self) -> Result<FilterExpr> {
        let mut left = self.parse_primary_expr()?;
        while self.eat_ident_upper("AND") {
            let right = self.parse_primary_expr()?;
            left = FilterExpr::And(vec![left, right]);
        }
        Ok(left)
    }
    fn parse_primary_expr(&mut self) -> Result<FilterExpr> {
        if matches!(self.peek().kind, TokenKind::LParen) {
            self.bump();
            let e = self.parse_or_expr()?;
            self.expect_punct(&TokenKind::RParen, ")")?;
            return Ok(e);
        }
        self.parse_predicate()
    }

    fn parse_predicate(&mut self) -> Result<FilterExpr> {
        let field = self.expect_ident_any()?;
        // text MATCH '...'
        if self.eat_ident_upper("MATCH") {
            let q = self.expect_string()?;
            // Map to TextMatch on field "text" (or the field name) â€” engine uses it as BM25 query.
            // We store as TextMatch { field, query }.
            return Ok(FilterExpr::Eq {
                field: "__text_match__".to_string(),
                value: crate::types::MetadataValue::String(q),
            });
        }
        // IN
        if self.eat_ident_upper("IN") {
            self.expect_punct(&TokenKind::LParen, "(")?;
            let mut values = Vec::new();
            if !matches!(self.peek().kind, TokenKind::RParen) {
                loop {
                    values.push(self.parse_metadata_value()?);
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.bump();
                        continue;
                    }
                    break;
                }
            }
            self.expect_punct(&TokenKind::RParen, ")")?;
            return Ok(FilterExpr::In { field, values });
        }
        // comparison
        let op_tok = self.bump();
        let value = self.parse_metadata_value()?;
        let expr = match op_tok.kind {
            TokenKind::Eq => FilterExpr::Eq { field, value },
            TokenKind::Neq => FilterExpr::Ne { field, value },
            TokenKind::Gt => FilterExpr::Gt { field, value },
            TokenKind::Gte => FilterExpr::Gte { field, value },
            TokenKind::Lt => FilterExpr::Lt { field, value },
            TokenKind::Lte => FilterExpr::Lte { field, value },
            _ => {
                return Err(LocusError::InvalidConfig(format!(
                    "expected comparison operator at {}:{}",
                    op_tok.line, op_tok.col
                )))
            }
        };
        Ok(expr)
    }

    fn parse_metadata_value(&mut self) -> Result<MetadataValue> {
        let t = self.peek().clone();
        match t.kind {
            TokenKind::String(s) => {
                self.bump();
                Ok(MetadataValue::String(s))
            }
            TokenKind::Int(v) => {
                self.bump();
                Ok(MetadataValue::Int64(v))
            }
            TokenKind::Float(v) => {
                self.bump();
                Ok(MetadataValue::Float64(v))
            }
            TokenKind::Bool(v) => {
                self.bump();
                Ok(MetadataValue::Bool(v))
            }
            _ => self.err("expected literal value (string, number, bool)"),
        }
    }
}

fn parse_metric(s: &str) -> Option<Metric> {
    match s.to_ascii_lowercase().as_str() {
        "cosine" => Some(Metric::Cosine),
        "l2" => Some(Metric::L2),
        "dot" | "ip" | "inner_product" => Some(Metric::Dot),
        _ => None,
    }
}
fn parse_quant(s: &str) -> Option<QuantizationMode> {
    match s.to_ascii_lowercase().as_str() {
        "fp32" | "f32" => Some(QuantizationMode::Fp32),
        "sq8" | "int8" => Some(QuantizationMode::Sq8),
        "binary" | "bq1" | "bit" => Some(QuantizationMode::Binary),
        _ => None,
    }
}
